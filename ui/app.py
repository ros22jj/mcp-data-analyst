"""Streamlit chat UI. Talks to the FastAPI backend only; it never touches the DB or the LLM.

Run:  streamlit run ui/app.py
"""

from __future__ import annotations

import os
import uuid

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = 120.0
SAMPLE = "sample"

st.set_page_config(page_title="AI Data Analyst", layout="wide")


# Streamlit Community Cloud: secrets become env vars, and the backend runs inside this process.
def _secret(name: str) -> str | None:
    try:
        return str(st.secrets[name])
    except Exception:  # no secrets file (local run) or key missing
        return None


for _k in ("GROQ_API_KEY", "GROQ_MODEL", "EMBEDDED_BACKEND"):
    if _secret(_k) and not os.getenv(_k):
        os.environ[_k] = _secret(_k)  # type: ignore[assignment]

if os.getenv("EMBEDDED_BACKEND") == "1":
    @st.cache_resource(show_spinner="Starting the analyst backend (first load takes ~30 s)...")
    def _boot() -> str | None:
        from embedded import start_backend
        return start_backend()

    _err = _boot()
    if _err:
        st.error(_err)
        st.stop()


# ----------------------------------------------------------------------------- backend calls

def _detail(r: httpx.Response) -> str:
    try:
        return str(r.json().get("detail", r.text))
    except ValueError:
        return r.text


def api_health() -> dict | None:
    try:
        r = httpx.get(f"{API_URL}/health", timeout=5)
        return r.json() if r.status_code == 200 else None
    except httpx.HTTPError:
        return None


def api_datasets() -> list[dict]:
    try:
        r = httpx.get(f"{API_URL}/datasets", timeout=10)
        return r.json()["datasets"] if r.status_code == 200 else []
    except (httpx.HTTPError, KeyError, ValueError):
        return []


def api_suggestions(dataset_id: str) -> list[str]:
    try:
        r = httpx.get(f"{API_URL}/datasets/{dataset_id}/suggestions", timeout=10)
        return r.json()["questions"] if r.status_code == 200 else []
    except (httpx.HTTPError, KeyError, ValueError):
        return []


def api_upload(files: list[tuple[str, bytes]], name: str, notes: str, dayfirst: bool) -> tuple[dict | None, str | None]:
    """Returns (dataset_info, None) on success or (None, error_message)."""
    try:
        r = httpx.post(
            f"{API_URL}/datasets",
            files=[("files", (fname, data, "application/octet-stream")) for fname, data in files],
            data={"name": name, "notes": notes, "dayfirst": "true" if dayfirst else "false"},
            timeout=TIMEOUT,
        )
    except httpx.ConnectError:
        return None, f"Cannot reach the backend at {API_URL}."
    except httpx.HTTPError as e:
        return None, f"Upload failed: {e}"
    if r.status_code != 201:
        return None, _detail(r)
    return r.json(), None


def api_delete_dataset(dataset_id: str) -> str | None:
    try:
        r = httpx.delete(f"{API_URL}/datasets/{dataset_id}", timeout=10)
    except httpx.HTTPError as e:
        return f"Delete failed: {e}"
    return None if r.status_code == 200 else _detail(r)


def api_chat(question: str, session_id: str, dataset_id: str) -> dict:
    """Always returns a result dict; connection problems come back in the 'error' field."""
    try:
        r = httpx.post(
            f"{API_URL}/chat",
            json={"question": question, "session_id": session_id, "dataset_id": dataset_id},
            timeout=TIMEOUT,
        )
    except httpx.ConnectError:
        return {"error": f"Cannot reach the backend at {API_URL}. Start it with: "
                         "uvicorn analyst.api:app --port 8000"}
    except httpx.TimeoutException:
        return {"error": "The request timed out. Try a simpler question."}
    except httpx.HTTPError as e:
        return {"error": f"Request failed: {e}"}

    if r.status_code == 429:
        return {"error": f"Slow down a little: {_detail(r)}"}
    if r.status_code != 200:
        return {"error": f"Backend error ({r.status_code}): {_detail(r)}"}
    return r.json()


# ----------------------------------------------------------------------------- rendering

def render_result(res: dict, key: str) -> None:
    if res.get("error"):
        st.error(res["error"])
    if res.get("insight"):
        st.markdown(res["insight"])

    if res.get("chart"):
        st.plotly_chart(go.Figure(res["chart"]), width="stretch", key=f"chart_{key}")

    table = res.get("table")
    if table and table.get("rows"):
        df = pd.DataFrame(table["rows"], columns=table["columns"])
        with st.expander(f"Data ({len(df)} rows{', truncated' if table.get('truncated') else ''})"):
            st.dataframe(df, width="stretch", hide_index=True)
            st.download_button(
                "Download CSV", df.to_csv(index=False), file_name="result.csv",
                mime="text/csv", key=f"csv_{key}",
            )

    queries = res.get("all_sql") or ([res["sql"]] if res.get("sql") else [])
    if queries:
        with st.expander("Generated SQL"):
            for q in queries:
                st.code(q, language="sql")

    meta = res.get("meta") or {}
    if meta.get("cached"):
        st.caption(f"Instant answer from cache (saved {meta.get('cache_age_s', 0):.0f}s ago): no LLM call was made.")
    elif meta.get("tools_used"):
        extra = f"  |  {meta['cached_queries']} cached quer{'y' if meta['cached_queries'] == 1 else 'ies'}" \
            if meta.get("cached_queries") else ""
        st.caption(
            f"{meta.get('row_count', 0)} rows  |  query {meta.get('query_time_ms', 0)} ms  |  "
            f"total {meta.get('total_time_ms', 0) / 1000:.1f}s  |  "
            f"tools: {' > '.join(meta['tools_used'])}{extra}"
        )


# ----------------------------------------------------------------------------- state

ss = st.session_state
ss.setdefault("session_id", uuid.uuid4().hex)
ss.setdefault("chats", {})            # dataset_id -> [{"role": "user", "content": str} | {"role": "assistant", "result": dict}]
ss.setdefault("uploader_key", 0)      # changing it empties the file uploader after a successful upload
ss.setdefault("pending_dataset", None)
ss.setdefault("flash", [])            # [(kind, text)] shown once in the sidebar

if ss.pending_dataset:                # a widget's value can only be set before it is created
    ss["dataset_id"] = ss.pending_dataset
    ss.pending_dataset = None

# ----------------------------------------------------------------------------- sidebar

clicked = None
with st.sidebar:
    st.header("AI Data Analyst")
    st.caption("Ask questions about your data in plain language.")

    health = api_health()
    if health is None:
        st.error("Backend offline")
        st.code("uvicorn analyst.api:app --port 8000", language="bash")
    elif not health.get("llm_ready"):
        st.warning("Backend is up, but GROQ_API_KEY is not set (see .env).")
    else:
        st.success(f"Backend online  |  {health.get('model', '')}")

    for kind, text in ss.flash:
        getattr(st, kind)(text)
    ss.flash = []

    datasets = api_datasets()
    by_id = {d["id"]: d for d in datasets}
    options = list(by_id) or [SAMPLE]
    if ss.get("dataset_id") not in options:
        ss["dataset_id"] = options[0]

    st.subheader("Dataset")
    dataset_id = st.selectbox(
        "Dataset", options, key="dataset_id", label_visibility="collapsed",
        format_func=lambda i: by_id[i]["name"] if i in by_id else i,
    )
    current = by_id.get(dataset_id)
    if current:
        n_rows = sum(t["rows"] for t in current["tables"])
        st.caption(f"{len(current['tables'])} table(s), {n_rows:,} rows in total")
        with st.expander("Schema"):
            for t in current["tables"]:
                st.markdown(f"**{t['table']}** ({t['rows']:,} rows)")
                st.caption(", ".join(f"{c['name']} ({c['type'].lower()})" for c in t["columns"]))
            if current["joins"]:
                st.markdown("**Likely joins**")
                st.caption("; ".join(current["joins"]))

    with st.expander("Upload your own data"):
        uploaded = st.file_uploader(
            "CSV, TSV or Excel (.xlsx)", type=["csv", "tsv", "txt", "xlsx"],
            accept_multiple_files=True, key=f"uploader_{ss.uploader_key}",
        )
        up_name = st.text_input("Dataset name (optional)", max_chars=60)
        up_notes = st.text_area(
            "Notes about the data (optional)", max_chars=1000, height=80,
            placeholder="e.g. 'amount is in INR; status = refunded means the sale was reversed'",
        )
        up_dayfirst = st.checkbox("Dates are day/month/year (e.g. 25/12/2024)")
        if st.button("Add dataset", width="stretch"):
            if not uploaded:
                st.warning("Choose at least one file first.")
            else:
                with st.spinner("Reading and profiling your data..."):
                    info, err = api_upload([(f.name, f.getvalue()) for f in uploaded], up_name, up_notes, up_dayfirst)
                if err:
                    st.error(err)
                else:
                    total = sum(t["rows"] for t in info["tables"])
                    ss.flash = [("success", f"Added '{info['name']}': {len(info['tables'])} table(s), {total:,} rows.")]
                    ss.flash += [("warning", w) for w in info.get("warnings", [])]
                    ss.pending_dataset = info["id"]
                    ss.uploader_key += 1
                    st.rerun()

    if dataset_id != SAMPLE and st.button("Delete this dataset", width="stretch"):
        err = api_delete_dataset(dataset_id)
        if err:
            st.error(err)
        else:
            ss.chats.pop(dataset_id, None)
            ss.pending_dataset = SAMPLE
            ss.flash = [("info", "Dataset deleted.")]
            st.rerun()

    st.subheader("Try these")
    for i, ex in enumerate(api_suggestions(dataset_id)):
        if st.button(ex, key=f"ex_{i}", width="stretch"):
            clicked = ex

    if st.button("New chat", width="stretch"):
        try:
            httpx.delete(f"{API_URL}/sessions/{ss.session_id}", timeout=5)
        except httpx.HTTPError:
            pass
        ss.session_id = uuid.uuid4().hex
        ss.chats = {}
        st.rerun()

# ----------------------------------------------------------------------------- main

title = by_id[dataset_id]["name"] if dataset_id in by_id else "AI Data Analyst"
st.title("AI Data Analyst")
st.caption(f"Dataset: {title}  |  MCP tools  |  read-only SQL  |  charts  |  powered by Groq")

messages = ss.chats.setdefault(dataset_id, [])
for i, msg in enumerate(messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_result(msg["result"], key=f"{dataset_id}_{i}")

question = st.chat_input("Ask a question about this dataset") or clicked
if question:
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Analysing..."):
            result = api_chat(question, ss.session_id, dataset_id)
        render_result(result, key=f"{dataset_id}_{len(messages)}")
    messages.append({"role": "assistant", "result": result})
