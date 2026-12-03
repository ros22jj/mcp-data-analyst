"""UI smoke tests using Streamlit's AppTest. The backend HTTP calls are faked."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

UI = str(Path(__file__).resolve().parent.parent / "ui" / "app.py")
SHOP = "shop_abc123"

RESULT = {
    "insight": "Delivered orders dominate.",
    "sql": "SELECT 1",
    "all_sql": ["SELECT order_status, COUNT(*) AS n FROM orders GROUP BY 1"],
    "table": {"columns": ["order_status", "n"], "rows": [["delivered", 19475], ["canceled", 510]], "truncated": False},
    "chart": {"data": [{"type": "bar", "x": ["delivered", "canceled"], "y": [19475, 510]}], "layout": {"title": {"text": "Orders"}}},
    "meta": {"tools_used": ["run_readonly_query", "make_chart"], "row_count": 2, "query_time_ms": 3.1, "total_time_ms": 1500},
    "error": None,
}


def ds(id_, name, table):
    return {"id": id_, "name": name, "notes": "", "created": None, "joins": ["a.x = b.x"],
            "tables": [{"table": table, "rows": 100, "columns": [{"name": "order_id", "type": "TEXT"}]}]}


DATASETS = {"datasets": [ds("sample", "Sample e-commerce (Olist-style)", "orders"), ds(SHOP, "Tiny Shop", "sales")]}


class Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._body, self.text = status, body, str(body)

    def json(self):
        return self._body


@pytest.fixture
def backend(monkeypatch):
    log = {"chat": [], "deleted": []}

    def get(url, **kw):
        if url.endswith("/health"):
            return Resp(200, {"status": "ok", "llm_ready": True, "model": "m"})
        if url.endswith("/datasets"):
            return Resp(200, DATASETS)
        if url.endswith("/suggestions"):
            name = url.split("/")[-2]
            return Resp(200, {"questions": [f"First question for {name}", "Second question"]})
        return Resp(404, {"detail": "not found"})

    def post(url, json=None, **kw):
        log["chat"].append(json)
        return Resp(200, RESULT)

    def delete(url, **kw):
        log["deleted"].append(url)
        return Resp(200, {"deleted": True})

    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "delete", delete)
    return log


def new_app() -> AppTest:
    return AppTest.from_file(UI, default_timeout=30).run()


def button(at, label):
    return next(b for b in at.sidebar.button if b.label == label)


def test_page_loads_with_dataset_picker_and_suggestions(backend):
    at = new_app()
    assert not at.exception
    assert any("Backend online" in s.value for s in at.sidebar.success)
    box = at.sidebar.selectbox[0]
    assert box.options == ["Sample e-commerce (Olist-style)", "Tiny Shop"] and box.value == "sample"
    labels = [b.label for b in at.sidebar.button]
    assert "First question for sample" in labels and "Add dataset" in labels and "Delete this dataset" not in labels


def test_asking_a_question_sends_dataset_and_renders_everything(backend):
    at = new_app()
    at.chat_input[0].set_value("order status split?").run()
    assert not at.exception
    assert backend["chat"][0]["question"] == "order status split?" and backend["chat"][0]["dataset_id"] == "sample"
    assert any("Delivered orders dominate." in m.value for m in at.markdown)
    assert at.dataframe and at.code
    assert any("run_readonly_query > make_chart" in c.value for c in at.caption)


def test_switching_dataset_changes_suggestions_and_keeps_chats_separate(backend):
    at = new_app()
    at.chat_input[0].set_value("question on sample").run()
    assert len(at.chat_message) == 2

    at.sidebar.selectbox[0].select(SHOP).run()
    assert not at.exception and len(at.chat_message) == 0                     # fresh chat for the other dataset
    assert "First question for " + SHOP in [b.label for b in at.sidebar.button]
    assert "Delete this dataset" in [b.label for b in at.sidebar.button]

    at.chat_input[0].set_value("question on shop").run()
    assert backend["chat"][-1]["dataset_id"] == SHOP and backend["chat"][-1]["session_id"] == backend["chat"][0]["session_id"]

    at.sidebar.selectbox[0].select("sample").run()
    assert len(at.chat_message) == 2                                          # the sample chat is still there


def test_example_button_sends_that_question_for_the_current_dataset(backend):
    at = new_app()
    at.sidebar.selectbox[0].select(SHOP).run()
    button(at, "First question for " + SHOP).click().run()
    assert not at.exception
    assert backend["chat"][0] == {"question": "First question for " + SHOP, "session_id": at.session_state.session_id, "dataset_id": SHOP}


def test_delete_dataset_calls_backend_and_falls_back_to_sample(backend):
    at = new_app()
    at.sidebar.selectbox[0].select(SHOP).run()
    button(at, "Delete this dataset").click().run()
    assert not at.exception
    assert backend["deleted"] and backend["deleted"][0].endswith(f"/datasets/{SHOP}")
    assert at.session_state.dataset_id == "sample"


def test_add_dataset_without_a_file_shows_a_warning(backend):
    at = new_app()
    button(at, "Add dataset").click().run()
    assert not at.exception and any("Choose at least one file" in w.value for w in at.sidebar.warning)


def test_new_chat_clears_messages_and_changes_session(backend):
    at = new_app()
    at.chat_input[0].set_value("hello").run()
    first_session = at.session_state.session_id
    button(at, "New chat").click().run()
    assert at.session_state.chats == {"sample": []} or at.session_state.chats.get("sample") == []
    assert at.session_state.session_id != first_session


def test_backend_offline_shows_helpful_message(monkeypatch):
    def boom(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", boom)
    monkeypatch.setattr(httpx, "post", boom)
    at = new_app()
    assert any("Backend offline" in e.value for e in at.sidebar.error)
    at.chat_input[0].set_value("hi").run()
    assert not at.exception
    assert any("uvicorn analyst.api:app" in e.value for e in at.error)


def test_backend_error_detail_is_shown(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda url, **kw: Resp(200, {"llm_ready": False}) if url.endswith("/health") else Resp(404, {}))
    monkeypatch.setattr(httpx, "post", lambda url, **kw: Resp(503, {"detail": "GROQ_API_KEY is not set."}))
    at = new_app()
    assert at.sidebar.warning
    at.chat_input[0].set_value("hi").run()
    assert any("GROQ_API_KEY is not set." in e.value for e in at.error)
