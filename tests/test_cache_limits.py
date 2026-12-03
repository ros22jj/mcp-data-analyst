"""Cache + rate limiting: unit tests with a fake clock, then API / MCP integration."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from mcp import Client

from analyst import config
from analyst.api import create_app
from analyst.cache import TTLCache
from analyst.llm import LLMError
from analyst.ratelimit import SlidingWindowLimiter
from helpers import FakeLLM, call, say, server_params

SQL = "SELECT order_status, COUNT(*) AS n FROM orders GROUP BY 1 ORDER BY 2 DESC"
CSV = b"id,amount\n1,10\n2,20\n3,30\n"


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


# ------------------------------------------------------------------ TTLCache

def test_cache_hit_miss_and_stats():
    c = TTLCache(10, 60, Clock())
    assert c.get("a") is None
    c.set("a", 1)
    value, age = c.get("a")
    assert value == 1 and age == 0
    s = c.stats()
    assert s["hits"] == 1 and s["misses"] == 1 and s["hit_rate"] == 0.5 and s["entries"] == 1


def test_cache_entry_expires_after_ttl():
    clock = Clock()
    c = TTLCache(10, 60, clock)
    c.set("a", 1)
    clock.t += 59
    assert c.get("a") is not None
    clock.t += 2   # 61 s old
    assert c.get("a") is None and len(c) == 0


def test_cache_evicts_least_recently_used():
    c = TTLCache(2, 60, Clock())
    c.set("a", 1)
    c.set("b", 2)
    c.get("a")          # "a" is now the most recently used
    c.set("c", 3)       # evicts "b"
    assert c.get("b") is None and c.get("a") is not None and c.get("c") is not None


def test_cache_delete_matching_and_clear():
    c = TTLCache(10, 60, Clock())
    for k in [("x", 1), ("x", 2), ("y", 1)]:
        c.set(k, k)
    assert c.delete_matching(lambda k: k[0] == "x") == 2 and len(c) == 1
    c.clear()
    assert len(c) == 0


@pytest.mark.parametrize("max_entries,ttl", [(0, 60), (10, 0)])
def test_disabled_cache_never_stores(max_entries, ttl):
    c = TTLCache(max_entries, ttl, Clock())
    c.set("a", 1)
    assert not c.enabled and c.get("a") is None and len(c) == 0


# ------------------------------------------------------------------ SlidingWindowLimiter

def test_limiter_blocks_then_allows_after_window():
    clock = Clock()
    lim = SlidingWindowLimiter(3, 60, clock)
    assert [lim.check("k") for _ in range(3)] == [0.0, 0.0, 0.0]
    wait = lim.check("k")
    assert 59 < wait <= 60
    clock.t += wait          # waiting exactly the advised time must work
    assert lim.check("k") == 0.0
    assert lim.stats()["blocked"] == 1 and lim.stats()["allowed"] == 4


def test_limiter_blocked_calls_are_not_recorded():
    clock = Clock()
    lim = SlidingWindowLimiter(1, 10, clock)
    lim.check("k")
    for _ in range(5):
        assert lim.check("k") > 0
    clock.t += 10
    assert lim.check("k") == 0.0


def test_limiter_keys_are_independent_and_zero_disables():
    lim = SlidingWindowLimiter(1, 60, Clock())
    assert lim.check("a") == 0.0 and lim.check("b") == 0.0 and lim.check("a") > 0
    off = SlidingWindowLimiter(0)
    assert all(off.check("a") == 0.0 for _ in range(100))


def test_limiter_memory_stays_bounded():
    clock = Clock()
    lim = SlidingWindowLimiter(1, 10, clock, max_keys=50)
    for i in range(200):
        clock.t += 1
        lim.check(f"user{i}")
    assert lim.stats()["tracked_keys"] < 60


# ------------------------------------------------------------------ API: answer cache

def chat(c, q, session="s", dataset="sample"):
    return c.post("/chat", json={"question": q, "session_id": session, "dataset_id": dataset})


def test_repeat_question_is_served_from_cache_without_llm_call():
    llm = FakeLLM([call("run_readonly_query", sql=SQL), say("Delivered dominates.")])
    with TestClient(create_app(llm)) as c:
        first = chat(c, "Order status split?", session="a").json()
        second = chat(c, "  order STATUS   split  ", session="b").json()   # other session, different spelling
        stats = c.get("/stats").json()
    assert len(llm.calls) == 2                        # the 2 calls of the first question; none for the repeat
    assert not first["meta"].get("cached")
    assert second["meta"]["cached"] is True and second["meta"]["cache_age_s"] >= 0
    assert second["insight"] == first["insight"] and second["table"] == first["table"]
    assert stats["answer_cache"]["hits"] == 1


def test_cache_hit_still_builds_history_for_follow_ups():
    llm = FakeLLM([say("first"), say("seed"), say("follow-up answer")])
    with TestClient(create_app(llm)) as c:
        chat(c, "Q1", session="a")                    # fills the cache
        chat(c, "Q1", session="b")                    # cache hit in a new session
        chat(c, "and by state?", session="b")         # follow-up must see Q1 + its answer
    msgs = llm.calls[-1][0]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[1]["content"] == "Q1" and msgs[2]["content"] == "first"


def test_follow_up_questions_are_not_cached():
    llm = FakeLLM([say("a1"), say("a2"), say("a3")])
    with TestClient(create_app(llm)) as c:
        chat(c, "Q1", session="a")
        chat(c, "same words", session="a")            # has history -> depends on context
        r = chat(c, "same words", session="b")        # fresh session, never cached before
    assert not r.json()["meta"].get("cached") and len(llm.calls) == 3


def test_errors_are_not_cached():
    llm = FakeLLM([LLMError("Groq rate limit reached"), say("fine now")])
    with TestClient(create_app(llm)) as c:
        assert chat(c, "Q1").json()["error"]
        again = chat(c, "Q1").json()
    assert again["insight"] == "fine now" and not again["meta"].get("cached")


def test_cache_is_per_dataset():
    llm = FakeLLM([say("sample answer"), say("shop answer")])
    with TestClient(create_app(llm)) as c:
        info = c.post("/datasets", files=[("files", ("sales.csv", CSV, "text/csv"))], data={"name": "Shop"}).json()
        a = chat(c, "total?", dataset="sample").json()
        b = chat(c, "total?", dataset=info["id"]).json()
    assert a["insight"] == "sample answer" and b["insight"] == "shop answer"


def test_deleting_a_dataset_drops_its_cached_answers():
    llm = FakeLLM([say("shop"), say("sample")])
    with TestClient(create_app(llm)) as c:
        info = c.post("/datasets", files=[("files", ("sales.csv", CSV, "text/csv"))], data={"name": "Shop"}).json()
        chat(c, "total?", dataset=info["id"])
        chat(c, "total?", dataset="sample")
        assert c.get("/stats").json()["answer_cache"]["entries"] == 2
        assert c.delete(f"/datasets/{info['id']}").status_code == 200
        entries = c.get("/stats").json()["answer_cache"]["entries"]
        still = chat(c, "total?", session="fresh", dataset="sample").json()
    assert entries == 1                                   # only the sample dataset's answer is left
    assert still["meta"]["cached"] is True


def test_answer_cache_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(config, "ANSWER_CACHE_TTL_S", 0)
    llm = FakeLLM([say("one"), say("two")])
    with TestClient(create_app(llm)) as c:
        chat(c, "Q", session="a")
        r = chat(c, "Q", session="b").json()
    assert r["insight"] == "two" and len(llm.calls) == 2


# ------------------------------------------------------------------ API: rate limiting

def test_chat_rate_limit_returns_429_with_retry_after(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_CHAT_PER_MIN", 2)
    llm = FakeLLM([say("a"), say("b"), say("c")])
    with TestClient(create_app(llm)) as c:
        assert chat(c, "q1", session="s").status_code == 200
        assert chat(c, "q2", session="s").status_code == 200
        r = chat(c, "q3", session="s")
        other = chat(c, "q4", session="other")        # a different session has its own budget
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
    assert "Try again in" in r.json()["detail"]
    assert other.status_code == 200


def test_cache_hits_do_not_use_up_the_rate_limit(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_CHAT_PER_MIN", 1)
    llm = FakeLLM([say("only call")])
    with TestClient(create_app(llm)) as c:
        assert chat(c, "Q", session="a").status_code == 200       # uses a's single slot
        for i in range(5):                                         # five other sessions, all cache hits
            assert chat(c, "Q", session=f"x{i}").json()["meta"]["cached"] is True
        assert c.get("/stats").json()["chat_limiter"]["blocked"] == 0


def test_blocked_chat_does_not_reach_the_llm(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_CHAT_PER_MIN", 1)
    llm = FakeLLM([say("a")])
    with TestClient(create_app(llm)) as c:
        chat(c, "q1", session="s")
        assert chat(c, "q2", session="s").status_code == 429
    assert len(llm.calls) == 1


def test_upload_rate_limit(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_UPLOAD_PER_MIN", 2)
    with TestClient(create_app(FakeLLM([]))) as c:
        codes = [c.post("/datasets", files=[("files", (f"s{i}.csv", CSV, "text/csv"))]).status_code for i in range(3)]
    assert codes == [201, 201, 429]


def test_limits_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_CHAT_PER_MIN", 0)
    llm = FakeLLM([say(str(i)) for i in range(15)])
    with TestClient(create_app(llm)) as c:
        assert all(chat(c, f"q{i}", session="s").status_code == 200 for i in range(15))


# ------------------------------------------------------------------ MCP server: SQL result cache

async def test_mcp_query_cache_marks_repeat_queries_and_returns_same_rows():
    async with Client(server_params()) as mcp:
        first = (await mcp.call_tool("run_readonly_query", {"sql": SQL, "dataset": "sample"})).structured_content
        again = (await mcp.call_tool("run_readonly_query", {"sql": "select  order_status,\n COUNT(*) AS n FROM orders "
                                                                    "GROUP BY 1 ORDER BY 2 DESC", "dataset": "sample"})).structured_content
        chart = await mcp.call_tool("make_chart", {"sql": SQL, "chart_type": "bar", "x": "order_status", "y": "n",
                                                    "dataset": "sample"})
    assert not first.get("cached")
    assert again["rows"] == first["rows"]
    assert chart.structured_content["points"] > 0 and not chart.is_error


async def test_mcp_cached_flag_on_identical_sql():
    async with Client(server_params()) as mcp:
        a = (await mcp.call_tool("run_readonly_query", {"sql": SQL, "dataset": "sample"})).structured_content
        b = (await mcp.call_tool("run_readonly_query", {"sql": SQL, "dataset": "sample"})).structured_content
    assert not a.get("cached") and b["cached"] is True and a["rows"] == b["rows"]


async def test_mcp_unsafe_sql_is_never_cached_or_allowed():
    async with Client(server_params()) as mcp:
        for _ in range(2):
            r = (await mcp.call_tool("run_readonly_query", {"sql": "DROP TABLE orders", "dataset": "sample"})).structured_content
            assert "error" in r and not r.get("cached")


async def test_mcp_cache_misses_after_database_file_changes(datasets_dir):
    """The key contains the file's mtime, so a changed database can never serve stale rows."""
    import os
    from analyst import datasets
    info = datasets.ingest([("sales.csv", CSV)], "Shop", "", False)
    db = datasets.db_path_for(info["id"])
    q = {"sql": "SELECT SUM(amount) AS s FROM sales", "dataset": info["id"]}
    async with Client(server_params()) as mcp:
        a = (await mcp.call_tool("run_readonly_query", q)).structured_content
        st = db.stat()
        os.utime(db, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        b = (await mcp.call_tool("run_readonly_query", q)).structured_content
    assert not a.get("cached") and not b.get("cached")
