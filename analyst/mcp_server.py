"""MCP server exposing the database to an LLM through 4 tools.

Run standalone (stdio):   python -m analyst.mcp_server
Inspect interactively:    npx @modelcontextprotocol/inspector python -m analyst.mcp_server   (optional)

Tools
    list_tables          -> which tables exist (+ likely joins, dataset notes)
    describe_table       -> columns with types, ranges, categories
    run_readonly_query   -> run a safe SELECT, get rows back
    make_chart           -> run a safe SELECT and return a Plotly chart (data never goes through the LLM)

Every tool takes a `dataset` id (default: the built-in sample). The agent injects it and hides it
from the LLM, so the model cannot switch to another dataset by itself.

IMPORTANT: stdout is the MCP transport. Never print() in this file - use stderr/logging.
"""

from __future__ import annotations

import json
from typing import Any, Literal

import pandas as pd
import plotly.express as px
from mcp.server.mcpserver import MCPServer

from . import config, datasets
from .cache import TTLCache
from .datasets import DatasetError
from .sql_guard import UnsafeSQLError, run_safe_query

mcp = MCPServer("data-analyst")

ChartType = Literal["bar", "line", "pie", "scatter", "histogram"]
MAX_BAR_CATEGORIES = 15
MAX_PIE_SLICES = 8


DEFAULT = config.DEFAULT_DATASET

# Same SQL on an unchanged database gives the same rows, so repeat queries (and the chart that
# re-runs the SQL of the question just asked) are served from memory. The key contains the DB
# file's mtime, so any change to the file makes old entries unreachable.
query_cache = TTLCache(config.QUERY_CACHE_MAX, config.QUERY_CACHE_TTL_S)


def _run_cached(sql: str, path) -> dict[str, Any]:
    """run_safe_query with a result cache. Errors are never cached (they raise before set)."""
    try:
        key = (str(path), path.stat().st_mtime_ns, " ".join(sql.split()))
    except OSError:
        return run_safe_query(sql, db_path=path)
    hit = query_cache.get(key)
    if hit is not None:
        return {**hit[0], "cached": True}
    result = run_safe_query(sql, db_path=path)
    query_cache.set(key, result)
    return result


def _resolve(dataset: str):
    """(db_path, None) or (None, error_dict)."""
    try:
        return datasets.db_path_for(dataset), None
    except DatasetError as e:
        return None, {"error": str(e)}


@mcp.tool()
def list_tables(dataset: str = DEFAULT) -> dict[str, Any]:
    """List all tables in the dataset with their row counts, likely joins and notes about the data."""
    path, err = _resolve(dataset)
    if err:
        return err
    info = datasets.get_info(dataset)
    return {
        "dataset": {"id": info["id"], "name": info["name"], "notes": info["notes"]},
        "tables": [{"table": t["table"], "rows": t["rows"]} for t in info["tables"]],
        "likely_joins": info["joins"],
    }


@mcp.tool()
def describe_table(table: str, dataset: str = DEFAULT) -> dict[str, Any]:
    """Show every column of one table: type, null count, distinct count, and value ranges,
    categories or examples. Use this before writing SQL so you use the exact column names."""
    path, err = _resolve(dataset)
    if err:
        return err
    prof = datasets.get_profile(dataset)
    names = [t["table"] for t in prof["tables"]]
    found = next((t for t in prof["tables"] if t["table"] == table), None)
    if found is None:
        return {"error": f"Unknown table '{table}'. Available tables: {names}"}
    return {
        "table": table,
        "rows": found["rows"],
        "columns": found["columns"],
        "foreign_keys": [j for j in prof["joins"] if f"{table}." in j],
    }


@mcp.tool()
def run_readonly_query(sql: str, dataset: str = DEFAULT) -> dict[str, Any]:
    """Run ONE read-only SQLite SELECT query and return the rows.
    Only SELECT / WITH...SELECT is allowed. Results are capped, so aggregate with
    GROUP BY and use ORDER BY ... LIMIT instead of selecting raw rows.
    Dates are TEXT in ISO format; use strftime('%Y-%m', col) for months."""
    path, err = _resolve(dataset)
    if err:
        return err
    try:
        return _run_cached(sql, path)
    except (UnsafeSQLError, FileNotFoundError) as e:
        return {"error": str(e)}


def _prepare_frame(
    df: pd.DataFrame, chart_type: str, x: str, y: str | None, color: str | None
) -> pd.DataFrame:
    """Keep charts readable: sort lines by x, cap bars at top N, fold small pie slices."""
    if y is not None:
        df = df.copy()
        df[y] = pd.to_numeric(df[y], errors="coerce")
        df = df.dropna(subset=[y])

    if chart_type == "line":
        return df.sort_values(x)
    if chart_type == "bar" and color is None and y is not None and df[x].nunique() > MAX_BAR_CATEGORIES:
        return df.sort_values(y, ascending=False).head(MAX_BAR_CATEGORIES)
    if chart_type == "pie" and y is not None:
        df = df.sort_values(y, ascending=False)
        if len(df) > MAX_PIE_SLICES:
            top, rest = df.head(MAX_PIE_SLICES), df.iloc[MAX_PIE_SLICES:]
            other = pd.DataFrame({x: ["Others"], y: [rest[y].sum()]})
            df = pd.concat([top[[x, y]], other], ignore_index=True)
        return df
    return df


@mcp.tool()
def make_chart(
    sql: str,
    chart_type: ChartType,
    x: str,
    y: str | None = None,
    title: str = "",
    color: str | None = None,
    dataset: str = DEFAULT,
) -> dict[str, Any]:
    """Run a read-only SELECT and draw a chart from its result.
    - chart_type: 'line' for trends over time, 'bar' for comparing categories,
      'pie' for share of a total, 'scatter' for relation between two numbers,
      'histogram' for a distribution.
    - x and y must be column names (or aliases) from the SELECT. y is optional only for histogram.
    - color: optional column to split into several series."""
    path, err = _resolve(dataset)
    if err:
        return err
    try:
        result = _run_cached(sql, path)
    except (UnsafeSQLError, FileNotFoundError) as e:
        return {"error": str(e)}

    if not result["rows"]:
        return {"error": "The query returned no rows, so there is nothing to chart."}

    df = pd.DataFrame(result["rows"], columns=result["columns"])
    for label, col in (("x", x), ("y", y), ("color", color)):
        if col is not None and col not in df.columns:
            return {
                "error": f"Column '{col}' (for {label}) is not in the query result. "
                f"Available columns: {list(df.columns)}"
            }
    if chart_type != "histogram" and y is None:
        return {"error": f"chart_type '{chart_type}' needs a y column."}

    df = _prepare_frame(df, chart_type, x, y, color)
    if df.empty:
        return {"error": "No numeric values found in the y column."}

    title = title or f"{y or ''} by {x}".strip()
    if chart_type == "bar":
        fig = px.bar(df, x=x, y=y, color=color, title=title)
    elif chart_type == "line":
        fig = px.line(df, x=x, y=y, color=color, title=title, markers=True)
    elif chart_type == "pie":
        fig = px.pie(df, names=x, values=y, title=title, hole=0.45)
    elif chart_type == "scatter":
        fig = px.scatter(df, x=x, y=y, color=color, title=title)
    else:
        fig = px.histogram(df, x=x, color=color, title=title)
    fig.update_layout(template="plotly_white", margin=dict(l=40, r=20, t=60, b=40))

    return {
        "chart_type": chart_type,
        "title": title,
        "points": int(len(df)),
        "sql": result["sql"],
        "plotly_json": json.loads(fig.to_json()),
    }


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
