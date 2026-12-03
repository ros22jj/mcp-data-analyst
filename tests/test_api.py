"""API tests: real FastAPI app + real MCP server subprocess + real DB. Only the LLM is scripted."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from analyst import config
from analyst.api import create_app
from analyst.llm import LLMError
from helpers import FakeLLM, call, say

SQL = "SELECT order_status, COUNT(*) AS n FROM orders GROUP BY 1 ORDER BY 2 DESC"


def test_health_lists_mcp_tools():
    with TestClient(create_app(FakeLLM([]))) as c:
        body = c.get("/health").json()
    assert body["status"] == "ok" and body["llm_ready"] is True
    assert body["mcp_tools"] == ["list_tables", "describe_table", "run_readonly_query", "make_chart"]


def test_schema_endpoint():
    with TestClient(create_app(FakeLLM([]))) as c:
        tables = {t["table"]: t for t in c.get("/schema").json()["tables"]}
    assert set(tables) == {"customers", "products", "orders", "order_items"}
    assert tables["orders"]["rows"] == 20000
    assert any(col["name"] == "order_status" for col in tables["orders"]["columns"])


def test_chat_returns_insight_sql_table_chart_meta():
    llm = FakeLLM([
        call("run_readonly_query", sql=SQL),
        call("make_chart", sql=SQL, chart_type="bar", x="order_status", y="n"),
        say("Most orders are delivered."),
    ])
    with TestClient(create_app(llm)) as c:
        r = c.post("/chat", json={"question": "order status split?", "session_id": "s1"})
    assert r.status_code == 200
    body = r.json()
    assert body["insight"] == "Most orders are delivered." and body["error"] is None
    assert body["sql"].startswith("SELECT") and body["table"]["columns"] == ["order_status", "n"]
    assert body["chart"]["data"]
    assert body["meta"]["tools_used"] == ["run_readonly_query", "make_chart"]


def test_follow_up_in_same_session_sends_history_but_other_session_does_not():
    llm = FakeLLM([say("first answer"), say("second answer"), say("fresh session")])
    with TestClient(create_app(llm)) as c:
        c.post("/chat", json={"question": "Q1", "session_id": "a"})
        c.post("/chat", json={"question": "Q2", "session_id": "a"})
        c.post("/chat", json={"question": "Q3", "session_id": "b"})
    roles = lambda i: [m["role"] for m in llm.calls[i][0]]
    assert roles(0) == ["system", "user"]
    assert roles(1) == ["system", "user", "assistant", "user"]
    assert llm.calls[1][0][1]["content"] == "Q1" and llm.calls[1][0][2]["content"] == "first answer"
    assert roles(2) == ["system", "user"]


def test_history_is_capped():
    from analyst.api import MAX_HISTORY_MESSAGES
    llm = FakeLLM([say(f"a{i}") for i in range(10)])
    with TestClient(create_app(llm)) as c:
        for i in range(10):
            c.post("/chat", json={"question": f"q{i}", "session_id": "s"})
    assert len(llm.calls[-1][0]) == 1 + MAX_HISTORY_MESSAGES + 1   # system + history + new question


def test_clear_session_forgets_history():
    llm = FakeLLM([say("one"), say("two")])
    with TestClient(create_app(llm)) as c:
        c.post("/chat", json={"question": "Q1", "session_id": "s"})
        assert c.delete("/sessions/s").json() == {"cleared": True}
        c.post("/chat", json={"question": "Q2", "session_id": "s"})
    assert [m["role"] for m in llm.calls[1][0]] == ["system", "user"]


def test_llm_failure_is_returned_as_error_field_not_500():
    with TestClient(create_app(FakeLLM([LLMError("Groq rate limit reached")]))) as c:
        r = c.post("/chat", json={"question": "hi"})
    assert r.status_code == 200 and r.json()["error"] == "Groq rate limit reached"


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "x" * 1001}])
def test_invalid_requests_rejected_with_422(payload):
    with TestClient(create_app(FakeLLM([]))) as c:
        assert c.post("/chat", json=payload).status_code == 422


def test_missing_api_key_gives_clear_503(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    with TestClient(create_app(llm=None)) as c:
        assert c.get("/health").json()["llm_ready"] is False
        r = c.post("/chat", json={"question": "hi"})
        assert c.get("/schema").status_code == 200        # MCP-backed endpoints still work
    assert r.status_code == 503 and "GROQ_API_KEY" in r.json()["detail"]


# ---------------------------------------------------------------- datasets (upload any CSV / Excel)

from conftest import SHOP_CSV  # noqa: E402


def upload(c, csv=SHOP_CSV, filename="sales.csv", **data):
    return c.post("/datasets", files=[("files", (filename, csv, "text/csv"))], data=data)


def test_upload_list_get_delete_roundtrip(datasets_dir):
    with TestClient(create_app(FakeLLM([]))) as c:
        r = upload(c, name="Tiny Shop", notes="Amount is INR")
        assert r.status_code == 201
        info = r.json()
        assert info["name"] == "Tiny Shop" and info["tables"][0]["table"] == "sales" and info["warnings"]

        ids = [d["id"] for d in c.get("/datasets").json()["datasets"]]
        assert ids == ["sample", info["id"]]
        assert c.get(f"/datasets/{info['id']}").json()["notes"] == "Amount is INR"
        assert c.get(f"/datasets/{info['id']}/suggestions").json()["questions"]
        assert c.get(f"/schema?dataset_id={info['id']}").json()["tables"][0]["rows"] == 3

        assert c.delete(f"/datasets/{info['id']}").json() == {"deleted": True}
        assert c.get(f"/datasets/{info['id']}").status_code == 404
        assert [d["id"] for d in c.get("/datasets").json()["datasets"]] == ["sample"]


def test_chat_on_uploaded_dataset_uses_its_schema_and_data(datasets_dir):
    llm = FakeLLM([call("run_readonly_query", sql="SELECT product, SUM(amount) AS total FROM sales GROUP BY 1 ORDER BY 2 DESC"),
                   say("Book leads.")])
    with TestClient(create_app(llm)) as c:
        ds = upload(c, name="Tiny Shop", notes="Amount is INR").json()["id"]
        body = c.post("/chat", json={"question": "best product?", "dataset_id": ds}).json()
    assert body["insight"] == "Book leads." and body["table"]["rows"] == [["Book", 99.0], ["Pen", 22.5]]
    system_prompt = llm.calls[0][0][0]["content"]
    assert "Tiny Shop" in system_prompt and "sales (3 rows)" in system_prompt and "Amount is INR" in system_prompt


def test_history_is_kept_separately_per_dataset(datasets_dir):
    llm = FakeLLM([say("a1"), say("b1"), say("a2")])
    with TestClient(create_app(llm)) as c:
        ds = upload(c).json()["id"]
        c.post("/chat", json={"question": "Q-sample", "session_id": "s"})
        c.post("/chat", json={"question": "Q-shop", "session_id": "s", "dataset_id": ds})
        c.post("/chat", json={"question": "Q-sample-2", "session_id": "s"})
    roles = lambda i: [m["role"] for m in llm.calls[i][0]]
    assert roles(1) == ["system", "user"]                                  # new dataset, no sample history
    assert roles(2) == ["system", "user", "assistant", "user"]
    assert llm.calls[2][0][1]["content"] == "Q-sample"


def test_deleting_a_dataset_forgets_its_history(datasets_dir):
    llm = FakeLLM([say("one")])
    with TestClient(create_app(llm)) as c:
        ds = upload(c).json()["id"]
        c.post("/chat", json={"question": "q", "session_id": "s", "dataset_id": ds})
        c.delete(f"/datasets/{ds}")
        assert c.app.state.sessions == {} and ds not in c.app.state.agent._prompts


def test_chat_with_unknown_dataset_is_404(datasets_dir):
    with TestClient(create_app(FakeLLM([]))) as c:
        r = c.post("/chat", json={"question": "hi", "dataset_id": "nope"})
    assert r.status_code == 404 and "Unknown dataset" in r.json()["detail"]


@pytest.mark.parametrize("bad_id", ["../etc", "UPPER", "a b", "x" * 41])
def test_chat_rejects_malformed_dataset_ids(bad_id):
    with TestClient(create_app(FakeLLM([]))) as c:
        assert c.post("/chat", json={"question": "hi", "dataset_id": bad_id}).status_code == 422


def test_upload_validation_errors(datasets_dir, monkeypatch):
    with TestClient(create_app(FakeLLM([]))) as c:
        assert upload(c, filename="x.pdf").status_code == 400
        assert upload(c, csv=b"a,b\n").status_code == 400
        assert c.post("/datasets").status_code == 422                                 # no files at all
        assert upload(c, name="x" * 61).status_code == 422                            # name too long
        monkeypatch.setattr(config, "MAX_UPLOAD_MB", 0)
        assert upload(c).status_code == 413


def test_sample_dataset_cannot_be_deleted_via_api():
    with TestClient(create_app(FakeLLM([]))) as c:
        r = c.delete("/datasets/sample")
        assert r.status_code == 400 and c.get("/datasets/sample").status_code == 200
        assert c.delete("/datasets/nope").status_code == 404


def test_upload_dayfirst_flag_is_applied(datasets_dir):
    csv = b"d,v\n05/06/2024,1\n07/08/2024,2\n"
    with TestClient(create_app(FakeLLM([call("run_readonly_query", sql="SELECT d FROM t WHERE v = 1"), say("ok")]))) as c:
        ds = upload(c, csv=csv, filename="t.csv", dayfirst="true").json()["id"]
        body = c.post("/chat", json={"question": "q", "dataset_id": ds}).json()
    assert body["table"]["rows"] == [["2024-06-05"]]
