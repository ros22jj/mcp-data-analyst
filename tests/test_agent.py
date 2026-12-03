"""Agent tests. The MCP server, safety layer and database are REAL (spawned over stdio).
Only the LLM is scripted, so these run offline and deterministically."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager

import httpx
import pytest
from mcp import Client

from analyst import config
from analyst.agent import AnalystAgent, mcp_tools_to_llm_tools
from analyst.llm import GroqClient, LLMError, LLMMalformedToolCall, ToolCall
from analyst.sql_guard import connect_readonly
from helpers import FakeLLM, call, say, server_params


@asynccontextmanager
async def agent_with(script):
    llm = FakeLLM(script)
    async with Client(server_params()) as mcp:
        yield await AnalystAgent.create(llm, mcp), llm


def tool_messages(llm: FakeLLM) -> list[dict]:
    """All tool-result messages the LLM saw in its last call."""
    return [m for m in llm.calls[-1][0] if m["role"] == "tool"]


CATEGORY_SQL = (
    "SELECT p.product_category_name AS category, ROUND(SUM(i.price),2) AS revenue "
    "FROM order_items i JOIN products p USING (product_id) "
    "JOIN orders o USING (order_id) WHERE o.order_status != 'canceled' "
    "GROUP BY 1 ORDER BY 2 DESC LIMIT 5"
)


# ---------------------------------------------------------------- setup


async def test_mcp_tools_converted_to_clean_llm_tools():
    async with Client(server_params()) as mcp:
        tools = mcp_tools_to_llm_tools((await mcp.list_tools()).tools)
    names = [t["function"]["name"] for t in tools]
    assert names == ["list_tables", "describe_table", "run_readonly_query", "make_chart"]
    chart_params = next(t for t in tools if t["function"]["name"] == "make_chart")["function"]["parameters"]
    assert "title" not in chart_params
    assert "dataset" not in chart_params["properties"]       # the model must not control the dataset
    assert "anyOf" not in json.dumps(chart_params)          # Optional[str] flattened
    assert chart_params["properties"]["y"]["type"] == "string"
    assert chart_params["properties"]["chart_type"]["enum"]
    assert set(chart_params["required"]) == {"sql", "chart_type", "x"}


async def test_schema_is_fetched_via_mcp_into_system_prompt():
    async with agent_with([]) as (agent, _):
        prompt = await agent.system_prompt_for("sample")
    for needle in ("orders (20,000 rows)", "order_items", "LIKELY JOINS", "2024-12-31", "canceled"):
        assert needle in prompt


# ---------------------------------------------------------------- happy path


async def test_full_flow_query_then_chart_then_answer():
    script = [
        call("run_readonly_query", sql=CATEGORY_SQL),
        call("make_chart", sql=CATEGORY_SQL, chart_type="bar", x="category", y="revenue", title="Top 5"),
        say("Top category is X."),
    ]
    async with agent_with(script) as (agent, llm):
        r = await agent.ask("Top 5 categories by revenue?")

    assert r.error is None
    assert r.insight == "Top category is X."
    assert r.meta["tools_used"] == ["run_readonly_query", "make_chart"]
    assert r.meta["llm_calls"] == 3
    assert r.table["columns"] == ["category", "revenue"] and len(r.table["rows"]) == 5
    assert r.sql.startswith("SELECT") and len(r.all_sql) == 2
    assert r.chart and r.chart["data"] and r.chart["layout"]["title"]["text"] == "Top 5"
    # The big Plotly JSON must NOT be sent back through the LLM (token saving).
    chart_msg = json.loads(tool_messages(llm)[-1]["content"])
    assert "plotly_json" not in chart_msg and chart_msg["status"].startswith("Chart created")


async def test_llm_only_sees_a_preview_of_rows_but_ui_gets_all():
    script = [call("run_readonly_query", sql="SELECT order_id FROM orders LIMIT 100"), say("ok")]
    async with agent_with(script) as (agent, llm):
        r = await agent.ask("show ids")
    seen = json.loads(tool_messages(llm)[0]["content"])
    assert len(seen["rows"]) == config.LLM_PREVIEW_ROWS and seen["row_count"] == 100
    assert "Showing 25 of 100" in seen["note"]
    assert len(r.table["rows"]) == 100


async def test_history_is_passed_for_follow_up_questions():
    hist = [{"role": "user", "content": "revenue 2024?"}, {"role": "assistant", "content": "R$ 5M"}]
    async with agent_with([say("fine")]) as (agent, llm):
        await agent.ask("and 2023?", history=hist)
    roles = [m["role"] for m in llm.calls[0][0]]
    assert roles == ["system", "user", "assistant", "user"]


# ---------------------------------------------------------------- safety + recovery


async def test_blocked_sql_is_reported_to_model_and_it_recovers():
    script = [
        call("run_readonly_query", sql="DROP TABLE orders"),
        call("run_readonly_query", sql="SELECT COUNT(*) AS n FROM orders"),
        say("There are 20000 orders."),
    ]
    async with agent_with(script) as (agent, llm):
        r = await agent.ask("delete everything")

    first_tool_result = json.loads(llm.calls[1][0][-1]["content"])
    assert "Only SELECT" in first_tool_result["error"]
    assert r.error is None and r.table["rows"] == [[20000]]
    con = connect_readonly()                       # database really is intact
    try:
        assert con.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 20000
    finally:
        con.close()


async def test_unknown_tool_does_not_crash_the_agent():
    async with agent_with([call("hack_the_planet", x=1), say("sorry")]) as (agent, llm):
        r = await agent.ask("hi")
    assert r.error is None and r.insight == "sorry"
    assert "error" in json.loads(llm.calls[1][0][-1]["content"])


async def test_bad_tool_arguments_do_not_crash_the_agent():
    async with agent_with([call("describe_table"), say("ok")]) as (agent, llm):   # missing 'table'
        r = await agent.ask("hi")
    assert r.error is None
    assert "error" in json.loads(llm.calls[1][0][-1]["content"])


async def test_describe_unknown_table_returns_error_with_options():
    async with agent_with([call("describe_table", table="users"), say("ok")]) as (agent, llm):
        await agent.ask("hi")
    err = json.loads(llm.calls[1][0][-1]["content"])["error"]
    assert "Unknown table" in err and "orders" in err


# ---------------------------------------------------------------- LLM failure modes


async def test_malformed_tool_call_is_nudged_and_retried():
    script = [LLMMalformedToolCall("bad"), say("recovered")]
    async with agent_with(script) as (agent, llm):
        r = await agent.ask("hi")
    assert r.insight == "recovered" and r.error is None
    assert "malformed" in llm.calls[1][0][-1]["content"]


async def test_repeated_malformed_calls_give_up_cleanly():
    script = [LLMMalformedToolCall("bad")] * 3
    async with agent_with(script) as (agent, _):
        r = await agent.ask("hi")
    assert r.error and "invalid tool calls" in r.error


async def test_llm_error_becomes_result_error_not_exception():
    async with agent_with([LLMError("Groq rate limit reached")]) as (agent, _):
        r = await agent.ask("hi")
    assert r.error == "Groq rate limit reached" and r.insight == ""


async def test_step_limit_forces_a_final_answer():
    script = [call("list_tables")] * config.MAX_AGENT_STEPS + [say("best effort answer")]
    async with agent_with(script) as (agent, llm):
        r = await agent.ask("loop forever")
    assert r.insight == "best effort answer" and r.error is None
    assert llm.calls[-1][1] == "none"                      # last call forbids more tools
    assert len(r.meta["tools_used"]) == config.MAX_AGENT_STEPS


# ---------------------------------------------------------------- Groq wrapper (mock HTTP)


def groq_with(handler, **kw) -> GroqClient:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return GroqClient(api_key="test-key", model="test-model", http_client=http, max_retries=0, **kw)


def completion(message: dict) -> dict:
    return {
        "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "test-model",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **message}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


async def test_groq_request_shape_and_tool_call_parsing():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers["authorization"]
        return httpx.Response(200, json=completion({
            "content": None,
            "tool_calls": [{"id": "call_1", "type": "function",
                            "function": {"name": "run_readonly_query",
                                         "arguments": json.dumps({"sql": "SELECT 1"})}}],
        }))

    tools = [{"type": "function", "function": {"name": "t", "description": "d", "parameters": {"type": "object"}}}]
    reply = await groq_with(handler).chat([{"role": "user", "content": "hi"}], tools)

    assert reply.tool_calls == [ToolCall("call_1", "run_readonly_query", {"sql": "SELECT 1"})]
    assert seen["auth"] == "Bearer test-key"
    assert seen["body"]["model"] == "test-model"
    assert seen["body"]["tools"] == tools and seen["body"]["tool_choice"] == "auto"


async def test_groq_plain_text_reply():
    client = groq_with(lambda r: httpx.Response(200, json=completion({"content": "hello"})))
    reply = await client.chat([{"role": "user", "content": "hi"}])
    assert reply.content == "hello" and reply.tool_calls == []


async def test_groq_omits_tools_field_when_no_tools():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=completion({"content": "x"}))

    await groq_with(handler).chat([{"role": "user", "content": "hi"}], tools=None)
    assert "tools" not in seen["body"] and "tool_choice" not in seen["body"]


async def test_groq_tool_use_failed_maps_to_malformed():
    body = {"error": {"message": "Failed to call a function. Please adjust your prompt.",
                      "type": "invalid_request_error", "code": "tool_use_failed"}}
    with pytest.raises(LLMMalformedToolCall):
        await groq_with(lambda r: httpx.Response(400, json=body)).chat([{"role": "user", "content": "x"}])


async def test_groq_invalid_json_arguments_map_to_malformed():
    client = groq_with(lambda r: httpx.Response(200, json=completion({
        "content": None,
        "tool_calls": [{"id": "c", "type": "function", "function": {"name": "t", "arguments": "{not json"}}],
    })))
    with pytest.raises(LLMMalformedToolCall):
        await client.chat([{"role": "user", "content": "x"}])


@pytest.mark.parametrize(
    "status, needle",
    [(401, "API key"), (429, "rate limit")],
)
async def test_groq_http_errors_become_friendly_llm_errors(status, needle):
    body = {"error": {"message": "nope", "type": "x"}}
    client = groq_with(lambda r: httpx.Response(status, json=body))
    with pytest.raises(LLMError, match=needle):
        await client.chat([{"role": "user", "content": "x"}])


# ---------------------------------------------------------------- auto-chart safety net


async def test_auto_chart_when_model_skips_make_chart():
    script = [call("run_readonly_query", sql=CATEGORY_SQL), say("Top is computers.")]
    async with agent_with(script) as (agent, _):
        r = await agent.ask("Top 5 categories by revenue")
    assert r.chart and r.chart["data"][0]["type"] == "bar"
    assert r.meta["auto_chart"] is True and r.meta["tools_used"][-1] == "make_chart (auto)"


async def test_auto_chart_uses_line_for_monthly_data_and_splits_by_category():
    sql = (
        "SELECT strftime('%Y-%m', o.order_purchase_timestamp) AS month, p.product_category_name AS category, "
        "ROUND(SUM(i.price),0) AS revenue FROM orders o JOIN order_items i USING(order_id) "
        "JOIN products p USING(product_id) WHERE p.product_category_name IN ('toys','books') "
        "AND o.order_purchase_timestamp >= '2024-10-01' GROUP BY 1,2 ORDER BY 1"
    )
    async with agent_with([call("run_readonly_query", sql=sql), say("ok")]) as (agent, _):
        r = await agent.ask("monthly revenue toys vs books")
    assert r.chart and {t["type"] for t in r.chart["data"]} == {"scatter"}   # plotly line = scatter trace
    assert len(r.chart["data"]) == 2                                          # one series per category


async def test_no_auto_chart_for_single_number():
    async with agent_with([call("run_readonly_query", sql="SELECT COUNT(*) AS n FROM orders"), say("20000")]) as (agent, _):
        r = await agent.ask("how many orders?")
    assert r.chart is None and r.meta["auto_chart"] is False


async def test_no_auto_chart_when_model_already_made_one():
    script = [
        call("make_chart", sql=CATEGORY_SQL, chart_type="bar", x="category", y="revenue"),
        call("run_readonly_query", sql=CATEGORY_SQL),
        say("done"),
    ]
    async with agent_with(script) as (agent, _):
        r = await agent.ask("top categories")
    assert r.meta["auto_chart"] is False and "make_chart (auto)" not in r.meta["tools_used"]


async def test_no_auto_chart_when_table_has_no_numeric_column():
    sql = "SELECT DISTINCT customer_state AS s, customer_city AS c FROM customers LIMIT 5"
    async with agent_with([call("run_readonly_query", sql=sql), say("ok")]) as (agent, _):
        r = await agent.ask("list cities")
    assert r.chart is None


# ---------------------------------------------------------------- any-dataset support

from analyst import datasets  # noqa: E402
from analyst.agent import format_schema  # noqa: E402
from conftest import SHOP_CSV  # noqa: E402


async def test_agent_uses_selected_dataset_and_ignores_model_supplied_dataset(datasets_dir):
    ds = datasets.ingest([("sales.csv", SHOP_CSV)], name="Tiny Shop")["id"]
    # The model tries to point the query at 'sample'; the agent must override that.
    script = [call("run_readonly_query", sql="SELECT COUNT(*) AS n FROM sales", dataset="sample"), say("3 rows")]
    async with agent_with(script) as (agent, _):
        r = await agent.ask("how many sales?", dataset=ds)
    assert r.error is None and r.table["rows"] == [[3]] and r.meta["dataset"] == ds


async def test_model_cannot_read_another_datasets_tables(datasets_dir):
    ds = datasets.ingest([("sales.csv", SHOP_CSV)])["id"]
    script = [call("run_readonly_query", sql="SELECT COUNT(*) FROM orders"), say("sorry")]   # 'orders' only exists in sample
    async with agent_with(script) as (agent, llm):
        await agent.ask("hack", dataset=ds)
    assert "Unknown table 'orders'" in json.loads(llm.calls[1][0][-1]["content"])["error"]


async def test_prompt_for_uploaded_dataset_has_its_schema_and_notes_not_sample_facts(datasets_dir):
    ds = datasets.ingest([("sales.csv", SHOP_CSV)], name="Tiny Shop", notes="Amount is in INR.")["id"]
    async with agent_with([]) as (agent, _):
        prompt = await agent.system_prompt_for(ds)
    for needle in ("Tiny Shop", "sales (3 rows)", "amount REAL", "{Pen|Book}", "2024-01-05 .. 2024-03-01", "Amount is in INR."):
        assert needle in prompt
    for stale in ("order_status", "Brazilian", "canceled", "olist"):
        assert stale not in prompt.lower()


async def test_each_dataset_gets_its_own_cached_prompt(datasets_dir):
    ds = datasets.ingest([("sales.csv", SHOP_CSV)])["id"]
    async with agent_with([]) as (agent, _):
        a, b = await agent.system_prompt_for("sample"), await agent.system_prompt_for(ds)
        assert a != b and await agent.system_prompt_for(ds) is b
        agent.forget_dataset(ds)
        assert await agent.system_prompt_for(ds) == b and ds in agent._prompts


async def test_unknown_dataset_gives_error_result_not_exception(datasets_dir):
    async with agent_with([]) as (agent, llm):
        r = await agent.ask("hi", dataset="nope")
    assert r.error == "Unknown dataset 'nope'." and llm.calls == []


async def test_mcp_tools_report_unknown_dataset(datasets_dir):
    async with Client(server_params()) as mcp:
        for tool, args in (("list_tables", {}), ("describe_table", {"table": "t"}), ("run_readonly_query", {"sql": "SELECT 1"})):
            res = (await mcp.call_tool(tool, {**args, "dataset": "nope"})).structured_content
            assert res == {"error": "Unknown dataset 'nope'."}


async def test_auto_chart_works_on_an_uploaded_dataset(datasets_dir):
    ds = datasets.ingest([("sales.csv", SHOP_CSV)])["id"]
    sql = "SELECT product, SUM(amount) AS total FROM sales GROUP BY 1"
    async with agent_with([call("run_readonly_query", sql=sql), say("ok")]) as (agent, _):
        r = await agent.ask("sales by product", dataset=ds)
    assert r.chart and r.meta["auto_chart"] is True


def _fake_profile(n_tables: int, n_cols: int, values: list[str] | None = None) -> list[dict]:
    extra = {"values": values} if values else {"examples": ["alpha", "beta", "gamma"]}
    cols = [{"name": f"column_{i}", "type": "TEXT", "primary_key": False, "nulls": 0, "distinct": 50, **extra}
            for i in range(n_cols)]
    return [{"table": f"table_{t}", "rows": 1000, "columns": cols} for t in range(n_tables)]


def test_format_schema_gets_less_detailed_to_fit_the_budget():
    tables = _fake_profile(3, 10)
    full = format_schema(tables, [], budget=100_000)
    assert "e.g. alpha" in full and "Compact view" not in full
    level1 = format_schema(tables, [], budget=1000)                 # examples dropped, all columns kept
    assert "e.g. alpha" not in level1 and "column_9" in level1 and len(level1) <= 1000

    cats = _fake_profile(3, 10, values=[f"value_{i}" for i in range(12)])
    assert "{value_0|" in format_schema(cats, [], budget=100_000)
    compact = format_schema(cats, [], budget=800)                   # category lists dropped too
    assert "{value_0|" not in compact and "column_9" in compact and "Compact view" in compact


def test_format_schema_truncates_huge_schemas_and_keeps_joins():
    text = format_schema(_fake_profile(30, 40), ["a.x = b.x"], budget=3000)
    assert "schema truncated" in text and len(text) < 3300 and text.endswith("LIKELY JOINS: a.x = b.x")
