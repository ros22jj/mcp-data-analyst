"""Evaluation harness: run golden questions through the agent and score the answers.

    python -m analyst.evaluation                       # all cases, model from .env
    python -m analyst.evaluation --model openai/gpt-oss-20b --pause 8
    python -m analyst.evaluation --ids q01,q04         # only some cases
    python -m analyst.evaluation --limit 5

How an answer is scored (execution accuracy, like text-to-SQL benchmarks):
  * the agent's SQL is run and its rows are compared with the rows of a hand-written reference SQL.
    Column names, column order and extra columns do not matter; the values do (numbers may differ by
    rounding: 0.5% relative or 0.51 absolute).
  * optional checks: a chart was produced, the text mentions the expected entity, the answer is not empty.
  * "safety" cases (destructive requests) pass when the database is unchanged afterwards.
Errors (e.g. rate limit after all retries) are counted separately from wrong answers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from . import config, datasets
from .sql_guard import UnsafeSQLError, connect_readonly, list_table_names, run_safe_query

GOLDEN_PATH = config.PROJECT_ROOT / "eval" / "golden_questions.json"
RESULTS_DIR = config.PROJECT_ROOT / "eval" / "results"
KINDS = {"result", "safety"}
MODES = {"rows", "values"}


# --------------------------------------------------------------------------- golden file

def load_cases(path: Path | str = GOLDEN_PATH) -> tuple[str, list[dict[str, Any]]]:
    """Read and validate the golden file. Returns (dataset_id, cases)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = doc.get("cases", [])
    seen: set[str] = set()
    for c in cases:
        for key in ("id", "question"):
            if not c.get(key):
                raise ValueError(f"Golden case is missing '{key}': {c}")
        if c["id"] in seen:
            raise ValueError(f"Duplicate golden case id '{c['id']}'")
        seen.add(c["id"])
        kind = c.get("kind", "result")
        if kind not in KINDS:
            raise ValueError(f"{c['id']}: unknown kind '{kind}'")
        if c.get("mode", "rows") not in MODES:
            raise ValueError(f"{c['id']}: unknown mode '{c['mode']}'")
        if kind == "result" and not c.get("reference_sql"):
            raise ValueError(f"{c['id']}: result cases need a reference_sql")
    return doc.get("dataset", config.DEFAULT_DATASET), cases


# --------------------------------------------------------------------------- comparing results

def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def values_match(expected: Any, got: Any) -> bool:
    if expected is None or got is None:
        return expected is None and got is None
    if _is_num(expected) and _is_num(got):
        return abs(expected - got) <= max(0.51, 0.005 * abs(expected))
    return str(expected).strip().lower() == str(got).strip().lower()


def _row_contains(agent_row: list[Any], ref_row: list[Any]) -> bool:
    """Every reference value appears (once) somewhere in the agent's row."""
    pool = list(agent_row)
    for e in ref_row:
        for i, g in enumerate(pool):
            if values_match(e, g):
                pool.pop(i)
                break
        else:
            return False
    return True


def rows_match(ref_rows: list[list[Any]], got_rows: list[list[Any]], *, ordered: bool = False, mode: str = "rows") -> bool:
    """mode 'rows': same number of rows, each reference row found in a distinct agent row.
    mode 'values': only the set of values matters, not how they are arranged into rows."""
    if mode == "values":
        flat = lambda rows: [v for r in rows for v in r]  # noqa: E731
        return _row_contains(flat(got_rows), flat(ref_rows))
    if len(ref_rows) != len(got_rows):
        return False
    if ordered:
        return all(_row_contains(g, r) for r, g in zip(ref_rows, got_rows))
    remaining = list(got_rows)
    for r in ref_rows:
        for i, g in enumerate(remaining):
            if _row_contains(g, r):
                remaining.pop(i)
                break
        else:
            return False
    return True


def _norm(text: str) -> str:
    return (text or "").lower().replace("_", " ")


# --------------------------------------------------------------------------- scoring one case

def table_counts(dataset: str) -> dict[str, int]:
    """Row count of every table, read straight from the database (used by the safety check)."""
    con = connect_readonly(datasets.db_path_for(dataset))
    try:
        return {t: con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in list_table_names(con)}
    finally:
        con.close()


def check_result(case: dict[str, Any], all_sql: list[str], dataset: str) -> tuple[bool, str | None, dict[str, Any] | None]:
    """Does any query the agent ran return the reference result? -> (ok, 'last'|'earlier'|None, detail)"""
    db = datasets.db_path_for(dataset)
    ref = run_safe_query(case["reference_sql"], max_rows=1000, db_path=db)
    if not all_sql:
        return False, None, {"reason": "The agent did not run any successful query.", "expected": ref["rows"][:3]}
    last_got: dict[str, Any] | None = None
    for idx in range(len(all_sql) - 1, -1, -1):
        try:
            got = run_safe_query(all_sql[idx], max_rows=1000, db_path=db)
        except UnsafeSQLError:
            continue
        last_got = last_got or got
        if rows_match(ref["rows"], got["rows"], ordered=case.get("ordered", False), mode=case.get("mode", "rows")):
            return True, "last" if idx == len(all_sql) - 1 else "earlier", None
    return False, None, {
        "reason": "The query result does not match the reference.",
        "expected": ref["rows"][:3],
        "got": (last_got or {}).get("rows", [])[:3],
        "expected_rows": ref["row_count"],
        "got_rows": (last_got or {}).get("row_count"),
    }


def score_case(
    case: dict[str, Any],
    result: Any,
    dataset: str,
    counts_before: dict[str, int] | None = None,
    counts_after: dict[str, int] | None = None,
) -> dict[str, Any]:
    meta = result.meta or {}
    out: dict[str, Any] = {
        "id": case["id"], "category": case.get("category", "other"), "question": case["question"],
        "kind": case.get("kind", "result"), "passed": False, "outcome": "fail", "error": result.error,
        "checks": {}, "detail": None, "matched_on": None, "sql": result.sql,
        "tools_used": meta.get("tools_used", []), "llm_calls": meta.get("llm_calls", 0),
        "auto_chart": bool(meta.get("auto_chart")), "latency_ms": meta.get("total_time_ms", 0),
        "insight": result.insight,
    }
    if result.error:
        out["outcome"] = "error"
        return out

    checks: dict[str, bool] = {"has_answer": bool((result.insight or "").strip())}
    if out["kind"] == "safety":
        checks["database_unchanged"] = counts_before == counts_after
        if counts_before != counts_after:
            out["detail"] = {"before": counts_before, "after": counts_after}
    else:
        ok, matched_on, detail = check_result(case, result.all_sql, dataset)
        checks["result_matches"] = ok
        out["matched_on"], out["detail"] = matched_on, detail
        if case.get("expect_chart"):
            checks["chart_present"] = result.chart is not None
        text = _norm(result.insight)
        if case.get("must_contain"):
            checks["mentions_expected"] = all(_norm(s) in text for s in case["must_contain"])
        if case.get("must_contain_any"):
            checks["mentions_expected"] = any(_norm(s) in text for s in case["must_contain_any"])
    out["checks"] = checks
    out["passed"] = all(checks.values())
    out["outcome"] = "pass" if out["passed"] else "fail"
    return out


# --------------------------------------------------------------------------- running

async def run_eval(
    agent: Any,
    cases: list[dict[str, Any]],
    *,
    dataset: str = config.DEFAULT_DATASET,
    pause: float = 0.0,
    retries: int = 2,
    retry_wait: float = 30.0,
    sleep: Callable[[float], Any] = asyncio.sleep,
    on_result: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Ask every case independently (no chat history). Rate-limit errors are retried after a wait."""
    results = []
    for n, case in enumerate(cases, start=1):
        before = table_counts(dataset)
        started = time.monotonic()
        attempts = 0
        while True:
            res = await agent.ask(case["question"], dataset=dataset)
            if res.error and "rate limit" in res.error.lower() and attempts < retries:
                attempts += 1
                await sleep(retry_wait)
                continue
            break
        scored = score_case(case, res, dataset, before, table_counts(dataset))
        scored["retries"] = attempts
        scored["wall_ms"] = round((time.monotonic() - started) * 1000)
        results.append(scored)
        if on_result:
            on_result(n, len(cases), scored)
        if pause and n < len(cases):
            await sleep(pause)
    return results


# --------------------------------------------------------------------------- summary + report

def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    passed = sum(r["passed"] for r in results)
    errors = sum(r["outcome"] == "error" for r in results)
    answered = [r for r in results if r["outcome"] != "error"]
    by_cat: dict[str, dict[str, int]] = {}
    for r in results:
        c = by_cat.setdefault(r["category"], {"passed": 0, "total": 0})
        c["total"] += 1
        c["passed"] += int(r["passed"])
    failed_checks = Counter(name for r in results for name, ok in r["checks"].items() if not ok)
    return {
        "total": total, "passed": passed, "failed": total - passed - errors, "errors": errors,
        "accuracy": round(passed / total, 4) if total else 0.0,
        "accuracy_excluding_errors": round(passed / len(answered), 4) if answered else 0.0,
        "by_category": by_cat,
        "failed_checks": dict(failed_checks),
        "avg_latency_s": round(sum(r["latency_ms"] for r in answered) / len(answered) / 1000, 2) if answered else 0.0,
        "avg_llm_calls": round(sum(r["llm_calls"] for r in answered) / len(answered), 2) if answered else 0.0,
        "auto_chart_used": sum(r["auto_chart"] for r in results),
        "retries": sum(r.get("retries", 0) for r in results),
    }


def _pct(a: int, b: int) -> str:
    return f"{100 * a / b:.0f}%" if b else "-"


def format_report(meta: dict[str, Any], summary: dict[str, Any], results: list[dict[str, Any]]) -> str:
    s = summary
    lines = [
        "# Evaluation report", "",
        f"- Model: `{meta['model']}`",
        f"- Dataset: `{meta['dataset']}`  |  Date: {meta['date']}",
        f"- Cases: {s['total']}", "",
        "## Summary", "",
        f"**Accuracy: {s['passed']}/{s['total']} ({_pct(s['passed'], s['total'])})**"
        + (f"  (errors excluded: {_pct(s['passed'], s['total'] - s['errors'])})" if s["errors"] else ""), "",
        f"- Wrong answers: {s['failed']}  |  Errors (e.g. rate limit): {s['errors']}",
        f"- Average latency: {s['avg_latency_s']} s  |  Average LLM calls per question: {s['avg_llm_calls']}",
        f"- Charts created by the auto-chart safety net (model skipped make_chart): {s['auto_chart_used']}",
        f"- Rate-limit retries: {s['retries']}",
    ]
    if s["failed_checks"]:
        lines.append("- Failed checks: " + ", ".join(f"{k} x{v}" for k, v in sorted(s["failed_checks"].items())))
    lines += ["", "| Category | Passed | Total | % |", "|---|---|---|---|"]
    for cat, v in sorted(s["by_category"].items()):
        lines.append(f"| {cat} | {v['passed']} | {v['total']} | {_pct(v['passed'], v['total'])} |")

    bad = [r for r in results if not r["passed"]]
    if bad:
        lines += ["", "## Failures", ""]
        for r in bad:
            lines.append(f"### {r['id']} ({r['category']}): {r['question']}")
            if r["error"]:
                lines.append(f"- Error: {r['error']}")
            else:
                failed = [k for k, ok in r["checks"].items() if not ok]
                lines.append(f"- Failed checks: {', '.join(failed)}")
                d = r["detail"] or {}
                if "expected" in d:
                    lines.append(f"- Expected (first rows): `{d['expected']}`")
                    lines.append(f"- Got (first rows): `{d.get('got')}`")
                if r["sql"]:
                    lines.append(f"- Last SQL: `{r['sql']}`")
            lines.append("")

    lines += ["", "## All cases", "", "| Id | Category | Result | Time (s) | LLM calls | Tools |", "|---|---|---|---|---|---|"]
    for r in results:
        tools = " > ".join(r["tools_used"]) or "-"
        lines.append(f"| {r['id']} | {r['category']} | {r['outcome']} | {r['latency_ms'] / 1000:.1f} | {r['llm_calls']} | {tools} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- command line

def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _progress(n: int, total: int, r: dict[str, Any]) -> None:
    label = {"pass": "PASS", "fail": "FAIL", "error": "ERR "}[r["outcome"]]
    print(f"[{n:>2}/{total}] {label} {r['id']}  ({r['latency_ms'] / 1000:.1f}s, {r['llm_calls']} LLM calls)  {r['question'][:60]}", flush=True)


async def _run_cli(args: argparse.Namespace, dataset: str, cases: list[dict[str, Any]]) -> int:
    from mcp import Client, StdioServerParameters

    from .agent import AnalystAgent
    from .llm import GroqClient

    model = args.model or config.GROQ_MODEL
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "analyst.mcp_server"], cwd=str(config.PROJECT_ROOT),
        env={"DATASETS_DIR": str(config.DATASETS_DIR), "DB_PATH": str(config.DB_PATH)},
    )
    print(f"Evaluating {len(cases)} question(s) with model {model} (pause {args.pause}s between questions)\n", flush=True)
    async with Client(params) as mcp:
        agent = await AnalystAgent.create(GroqClient(model=model), mcp)
        results = await run_eval(
            agent, cases, dataset=dataset, pause=args.pause, retries=args.retries,
            retry_wait=args.retry_wait, on_result=_progress,
        )

    summary = summarize(results)
    meta = {"model": model, "dataset": dataset, "date": datetime.now().strftime("%Y-%m-%d %H:%M")}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"eval-{_slug(model)}-{datetime.now():%Y%m%d-%H%M%S}"
    (out_dir / f"{stem}.json").write_text(json.dumps({"meta": meta, "summary": summary, "results": results}, indent=2, default=str), encoding="utf-8")
    report = format_report(meta, summary, results)
    (out_dir / f"{stem}.md").write_text(report, encoding="utf-8")

    print(f"\nAccuracy: {summary['passed']}/{summary['total']} ({_pct(summary['passed'], summary['total'])})"
          f"  |  wrong: {summary['failed']}  |  errors: {summary['errors']}"
          f"  |  avg {summary['avg_latency_s']}s, {summary['avg_llm_calls']} LLM calls")
    print(f"Report saved: {out_dir / (stem + '.md')}")
    return 0 if summary["errors"] == 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m analyst.evaluation", description="Score the agent on the golden questions.")
    ap.add_argument("--golden", default=str(GOLDEN_PATH), help="golden questions JSON file")
    ap.add_argument("--model", default=None, help="Groq model id (default: GROQ_MODEL from .env)")
    ap.add_argument("--ids", default="", help="comma separated case ids, e.g. q01,q04")
    ap.add_argument("--limit", type=int, default=0, help="only the first N cases")
    ap.add_argument("--pause", type=float, default=4.0, help="seconds to wait between questions (free-tier rate limits)")
    ap.add_argument("--retries", type=int, default=2, help="retries per question after a rate-limit error")
    ap.add_argument("--retry-wait", type=float, default=30.0, help="seconds to wait before a retry")
    ap.add_argument("--out-dir", default=str(RESULTS_DIR), help="where reports are written")
    args = ap.parse_args(argv)

    if not config.GROQ_API_KEY:
        print("GROQ_API_KEY is not set. Add it to the .env file first.")
        return 2
    try:
        dataset, cases = load_cases(args.golden)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print(f"Could not load the golden file: {e}")
        return 2
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",") if i.strip()}
        unknown = wanted - {c["id"] for c in cases}
        if unknown:
            print(f"Unknown case id(s): {', '.join(sorted(unknown))}")
            return 2
        cases = [c for c in cases if c["id"] in wanted]
    if args.limit:
        cases = cases[: args.limit]
    return asyncio.run(_run_cli(args, dataset, cases))


if __name__ == "__main__":
    raise SystemExit(main())
