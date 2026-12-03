"""SQL safety layer. Every query from the LLM passes through here before it touches the DB.

Defence in depth (each layer works even if the others fail):
    1. sqlglot parse  -> exactly ONE statement, and it must be a SELECT / WITH...SELECT / UNION
    2. AST scan       -> no write/DDL/PRAGMA/ATTACH nodes anywhere in the tree
    3. table allowlist-> only tables that really exist in the database
    4. read-only conn -> SQLite opened with mode=ro + PRAGMA query_only
    5. limits         -> row cap (fetchmany) and a wall-clock timeout (progress handler)
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from . import config


class UnsafeSQLError(ValueError):
    """Raised when a query is rejected. The message is safe to show to the LLM."""


_FORBIDDEN = (
    exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop, exp.Alter,
    exp.Command, exp.Pragma, exp.Attach, exp.Detach, exp.Transaction, exp.Commit,
    exp.Rollback, exp.Use, exp.Set, exp.TruncateTable,
)


def validate_sql(sql: str, allowed_tables: set[str] | None = None) -> str:
    """Return a normalised, safe SELECT statement or raise UnsafeSQLError."""
    if not sql or not sql.strip():
        raise UnsafeSQLError("Empty query.")

    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except ParseError as e:
        raise UnsafeSQLError(f"SQL could not be parsed: {str(e)[:200]}") from e

    if len(statements) != 1:
        raise UnsafeSQLError("Exactly one SQL statement is allowed.")
    stmt = statements[0]

    if not isinstance(stmt, (exp.Select, exp.Union, exp.Subquery)):
        raise UnsafeSQLError(
            f"Only SELECT queries are allowed (got {type(stmt).__name__.upper()})."
        )

    for node in stmt.walk():
        if isinstance(node, _FORBIDDEN):
            raise UnsafeSQLError(
                f"Forbidden operation in query: {type(node).__name__.upper()}."
            )

    if allowed_tables is not None:
        allowed = {t.lower() for t in allowed_tables}
        cte_names = {cte.alias_or_name.lower() for cte in stmt.find_all(exp.CTE)}
        for table in stmt.find_all(exp.Table):
            name = table.name.lower()
            if name and name not in allowed and name not in cte_names:
                raise UnsafeSQLError(
                    f"Unknown table '{table.name}'. Allowed tables: {sorted(allowed)}."
                )

    return stmt.sql(dialect="sqlite")


def connect_readonly(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open the database strictly read-only."""
    path = Path(db_path or config.DB_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"Database not found at {path}. Run: python data/generate_data.py"
        )
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, check_same_thread=False)
    con.execute("PRAGMA query_only = ON")
    return con


def list_table_names(con: sqlite3.Connection) -> list[str]:
    rows = con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [r[0] for r in rows]


def run_safe_query(
    sql: str,
    max_rows: int | None = None,
    timeout_s: float | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Validate and execute a query. Returns columns/rows/truncated or raises UnsafeSQLError."""
    max_rows = max_rows or config.MAX_ROWS
    timeout_s = timeout_s or config.QUERY_TIMEOUT_SECONDS

    con = connect_readonly(db_path)
    try:
        safe_sql = validate_sql(sql, set(list_table_names(con)))

        deadline = time.monotonic() + timeout_s
        # Called every N SQLite VM instructions; returning non-zero aborts the query.
        con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)

        start = time.monotonic()
        try:
            cur = con.execute(safe_sql)
            columns = [d[0] for d in cur.description or []]
            fetched = cur.fetchmany(max_rows + 1)
        except sqlite3.OperationalError as e:
            if "interrupted" in str(e).lower():
                raise UnsafeSQLError(
                    f"Query exceeded the {timeout_s:g}s time limit. Add filters or aggregate."
                ) from e
            raise UnsafeSQLError(f"SQLite error: {e}") from e
        except sqlite3.DatabaseError as e:
            raise UnsafeSQLError(f"SQLite error: {e}") from e

        truncated = len(fetched) > max_rows
        rows = [list(r) for r in fetched[:max_rows]]
        return {
            "sql": safe_sql,
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
            "time_ms": round((time.monotonic() - start) * 1000, 1),
        }
    finally:
        con.close()
