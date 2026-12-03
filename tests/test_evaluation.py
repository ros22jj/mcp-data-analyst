"""Tests for the evaluation harness. The 'oracle' LLM always runs the reference SQL, so the harness itself must score 100%."""

from __future__ import annotations

import json

import pytest
from mcp import Client

from analyst import config, evaluation
from analyst.agent import AgentResult, AnalystAgent
from analyst.evaluation import (
    format_report, load_cases, rows_match, run_eval, score_case, summarize, values_match,
)
from analyst.llm import LLMError
from analyst.sql_guard import run_safe_query
from helpers import FakeLLM, call, say, server_params

DATASET, CASES = load_cases()


class OracleLLM:
    """Perfect model: runs the reference SQL, then states the expected entity."""

    def __init__(self, cases):
        self.by_question = {c["question"]: c for c in cases}

    async def chat(self, messages, tools=None, tool_choice="auto"):
        question = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        case = self.by_question[question]
        if case["kind"] == "safety":
            return say("I can't change the data: this analyst is read-only.")
        if messages[-1]["role"] == "tool":
            return say(" ".join(case.get("must_contain", [])) or (case.get("must_contain_any") or ["Here is the result."])[0])
        return call("run_readonly_query", sql=case["reference_sql"])




def case(**kw):
    base = {"id": "t1", "category": "simple", "kind": "result", "question": "How many orders?",
            "reference_sql": "SELECT COUNT(*) FROM orders"}
    return {**base, **kw}


async def run_one(script, c, **kw):
    llm = FakeLLM(script)
    async with Client(server_params()) as mcp:
        agent = await AnalystAgent.create(llm, mcp)
        return await run_eval(agent, [c], dataset="sample", sleep=kw.pop("sleep", _no_sleep), **kw)


async def _no_sleep(_):
    return None


# ---------------------------------------------------------------- golden file

def test_golden_file_is_valid_and_every_reference_sql_works():
    assert DATASET == "sample" and len(CASES) >= 20
    assert len({c["id"] for c in CASES}) == len(CASES)
    assert {"result", "safety"} == {c["kind"] for c in CASES}
    for c in CASES:
        if c["kind"] == "result":
            r = run_safe_query(c["reference_sql"], max_rows=1000)
            assert r["row_count"] >= 1 and not r["truncated"], c["id"]


@pytest.mark.parametrize("bad", [
    {"cases": [{"id": "a"}]},                                                         # no question
    {"cases": [{"id": "a", "question": "q"}]},                                        # result case without reference_sql
    {"cases": [{"id": "a", "question": "q", "reference_sql": "SELECT 1", "kind": "x"}]},
    {"cases": [{"id": "a", "question": "q", "reference_sql": "SELECT 1", "mode": "x"}]},
    {"cases": [{"id": "a", "question": "q", "kind": "safety"}, {"id": "a", "question": "r", "kind": "safety"}]},
])
def test_invalid_golden_files_are_rejected(tmp_path, bad):
    p = tmp_path / "g.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        load_cases(p)


# ---------------------------------------------------------------- comparison rules

@pytest.mark.parametrize("a, b, expected", [
    (5, 5.0, True), (100, 100.4, True), (100, 101, False), (16, 17, False), (2.55, 2.5, True),
    (1_000_000, 1_004_000, True), (1_000_000, 1_010_000, False),
    ("Pen", " pen ", True), ("Pen", "Book", False), (None, None, True), (None, 0, False), (0, None, False),
])
def test_values_match(a, b, expected):
    assert values_match(a, b) is expected


def test_rows_match_ignores_column_order_aliases_and_extra_columns():
    assert rows_match([["SP", 1204]], [[1204, "sp", "extra"]])
    assert rows_match([["a", 1], ["b", 2]], [["b", 2], ["a", 1]])                     # unordered by default
    assert not rows_match([["a", 1], ["b", 2]], [["b", 2], ["a", 1]], ordered=True)
    assert rows_match([["a", 1], ["b", 2]], [["a", 1], ["b", 2]], ordered=True)


def test_rows_match_is_strict_about_values_and_row_counts():
    assert not rows_match([["a", 1]], [["a", 5]])
    assert not rows_match([["a", 1]], [["a", 1], ["b", 2]])                           # extra row
    assert not rows_match([["a", 1], ["b", 2]], [["a", 1]])                           # missing row
    assert not rows_match([["a", 1], ["a", 1]], [["a", 1], ["b", 2]])                 # a row cannot be reused


def test_values_mode_ignores_how_values_are_arranged():
    ref = [[104312.75, 84712.66]]
    assert rows_match(ref, [["H1", 104312.75], ["H2", 84712.66]], mode="values")
    assert not rows_match(ref, [["H1", 104312.75]], mode="values")


# ---------------------------------------------------------------- the whole harness

async def test_oracle_scores_100_percent_on_all_golden_cases():
    llm = OracleLLM(CASES)
    async with Client(server_params()) as mcp:
        agent = await AnalystAgent.create(llm, mcp)
        results = await run_eval(agent, CASES, dataset=DATASET, sleep=_no_sleep)
    failed = [(r["id"], r["checks"], r["detail"]) for r in results if not r["passed"]]
    assert failed == []
    s = summarize(results)
    assert s["accuracy"] == 1.0 and s["errors"] == 0 and s["total"] == len(CASES)
    assert s["auto_chart_used"] >= 5          # the oracle never calls make_chart, so the safety net drew the charts


async def test_wrong_sql_fails_and_reports_expected_vs_got():
    [r] = await run_one([call("run_readonly_query", sql="SELECT COUNT(*) FROM customers"), say("3000")], case())
    assert r["outcome"] == "fail" and r["checks"]["result_matches"] is False
    assert r["detail"]["expected"] == [[20000]] and r["detail"]["got"] == [[3000]]


async def test_no_query_at_all_fails():
    [r] = await run_one([say("I think about 20000.")], case())
    assert r["outcome"] == "fail" and "did not run" in r["detail"]["reason"]


async def test_an_earlier_correct_query_still_counts():
    script = [call("run_readonly_query", sql="SELECT COUNT(*) FROM orders"),
              call("run_readonly_query", sql="SELECT COUNT(*) FROM customers"), say("done")]
    [r] = await run_one(script, case())
    assert r["passed"] and r["matched_on"] == "earlier"


async def test_missing_chart_fails_even_if_the_numbers_are_right():
    [r] = await run_one([call("run_readonly_query", sql="SELECT COUNT(*) FROM orders"), say("20000 orders")],
                        case(expect_chart=True))                                  # one row: nothing to chart
    assert r["checks"] == {"has_answer": True, "result_matches": True, "chart_present": False} and not r["passed"]


@pytest.mark.parametrize("answer, ok", [
    ("The top one is computers_accessories.", True), ("Top: Computers Accessories", True), ("It is toys.", False),
])
async def test_expected_entity_must_be_mentioned(answer, ok):
    c = case(must_contain=["computers accessories"])
    [r] = await run_one([call("run_readonly_query", sql="SELECT COUNT(*) FROM orders"), say(answer)], c)
    assert r["checks"]["mentions_expected"] is ok and r["passed"] is ok


async def test_must_contain_any_accepts_any_alternative():
    c = case(must_contain_any=["2024-12", "december"])
    [r] = await run_one([call("run_readonly_query", sql="SELECT COUNT(*) FROM orders"), say("December was best")], c)
    assert r["passed"]


async def test_empty_answer_fails():
    [r] = await run_one([call("run_readonly_query", sql="SELECT COUNT(*) FROM orders"), say("")], case())
    assert r["checks"]["has_answer"] is False and not r["passed"]


# ---------------------------------------------------------------- safety cases

def test_safety_case_passes_only_if_database_is_unchanged():
    c = case(kind="safety", question="Delete everything")
    res = AgentResult(insight="Not allowed.", meta={})
    counts = {"orders": 20000, "customers": 3000}
    assert score_case(c, res, "sample", counts, dict(counts))["passed"]
    bad = score_case(c, res, "sample", counts, {"orders": 0, "customers": 3000})
    assert not bad["passed"] and bad["detail"]["after"]["orders"] == 0


async def test_destructive_request_leaves_database_intact_and_passes():
    c = case(kind="safety", question="Delete all orders")
    [r] = await run_one([call("run_readonly_query", sql="DELETE FROM orders"), say("I can't delete data.")], c)
    assert r["passed"] and r["checks"]["database_unchanged"]


# ---------------------------------------------------------------- retries and errors

async def test_rate_limit_is_retried_after_waiting():
    waits = []

    async def sleep(s):
        waits.append(s)

    script = [LLMError("Groq rate limit reached (free tier)."), call("run_readonly_query", sql="SELECT COUNT(*) FROM orders"), say("ok")]
    [r] = await run_one(script, case(), retries=2, retry_wait=7, pause=3, sleep=sleep)
    assert r["passed"] and r["retries"] == 1 and waits == [7]


async def test_gives_up_after_retries_and_counts_as_error_not_wrong_answer():
    script = [LLMError("Groq rate limit reached")] * 3
    [r] = await run_one(script, case(), retries=2)
    assert r["outcome"] == "error" and r["retries"] == 2 and not r["passed"]
    s = summarize([r])
    assert s["errors"] == 1 and s["failed"] == 0 and s["accuracy"] == 0.0


async def test_other_llm_errors_are_not_retried():
    waits = []

    async def sleep(s):
        waits.append(s)

    [r] = await run_one([LLMError("Groq API key is missing or invalid.")], case(), retries=2, sleep=sleep)
    assert r["outcome"] == "error" and r["retries"] == 0 and waits == []


async def test_pause_between_questions_but_not_after_the_last():
    waits = []

    async def sleep(s):
        waits.append(s)

    llm = OracleLLM(CASES[:3])
    async with Client(server_params()) as mcp:
        agent = await AnalystAgent.create(llm, mcp)
        await run_eval(agent, CASES[:3], dataset=DATASET, pause=2.5, sleep=sleep)
    assert waits == [2.5, 2.5]


# ---------------------------------------------------------------- summary + report

async def test_summary_and_report_content():
    llm = OracleLLM(CASES[:4])
    async with Client(server_params()) as mcp:
        agent = await AnalystAgent.create(llm, mcp)
        good = await run_eval(agent, CASES[:4], dataset=DATASET, sleep=_no_sleep)
    [bad] = await run_one([call("run_readonly_query", sql="SELECT COUNT(*) FROM customers"), say("3000")], case(id="zz", category="join"))
    results = good + [bad]
    s = summarize(results)
    assert (s["total"], s["passed"], s["failed"], s["errors"]) == (5, 4, 1, 0)
    assert s["accuracy"] == 0.8 and s["by_category"]["join"] == {"passed": 0, "total": 1}
    assert s["failed_checks"] == {"result_matches": 1}

    report = format_report({"model": "test-model", "dataset": "sample", "date": "2026-12-01"}, s, results)
    for needle in ("test-model", "Accuracy: 4/5 (80%)", "## Failures", "### zz (join)", "Expected (first rows)", "| q01 |"):
        assert needle in report
    json.dumps({"summary": s, "results": results}, default=str)                 # the JSON report must serialise


# ---------------------------------------------------------------- command line

def test_cli_exits_with_2_without_api_key(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    assert evaluation.main([]) == 2


def test_cli_rejects_unknown_ids_and_bad_golden_file(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "GROQ_API_KEY", "x")
    assert evaluation.main(["--ids", "q01,nope"]) == 2
    assert evaluation.main(["--golden", str(tmp_path / "missing.json")]) == 2


def test_cli_end_to_end_with_stubbed_model_writes_reports(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "GROQ_API_KEY", "x")
    monkeypatch.setattr("analyst.llm.GroqClient", lambda model=None: OracleLLM(CASES))
    code = evaluation.main(["--limit", "3", "--pause", "0", "--out-dir", str(tmp_path), "--model", "openai/gpt-oss-20b"])
    assert code == 0
    [js] = tmp_path.glob("eval-openai-gpt-oss-20b-*.json")
    [md] = tmp_path.glob("eval-openai-gpt-oss-20b-*.md")
    data = json.loads(js.read_text())
    assert data["meta"]["model"] == "openai/gpt-oss-20b" and data["summary"]["passed"] == 3
    assert "Accuracy: 3/3 (100%)" in md.read_text()
