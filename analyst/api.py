"""FastAPI backend. Sits between the UI and the agent.

    Streamlit  --HTTP-->  FastAPI  -->  AnalystAgent (LLM + MCP client)  --stdio-->  MCP server  -->  SQLite

Run:  uvicorn analyst.api:app --port 8000
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import copy
import sys
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from mcp import Client, StdioServerParameters
from pydantic import BaseModel, Field

from . import config, datasets
from .agent import AnalystAgent, _structured
from .cache import TTLCache
from .llm import GroqClient, LLMClient
from .ratelimit import SlidingWindowLimiter

MAX_HISTORY_MESSAGES = 8   # last 4 question/answer pairs are sent back to the model
MAX_SESSIONS = 200         # in-memory only; oldest session is dropped beyond this


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    session_id: str = Field(default="default", min_length=1, max_length=64)
    dataset_id: str = Field(default=config.DEFAULT_DATASET, pattern=r"^[a-z0-9_]{1,40}$")


def _question_key(dataset_id: str, question: str) -> tuple[str, str]:
    """Same question modulo case / spacing / trailing punctuation -> same cache entry."""
    return dataset_id, " ".join(question.lower().split()).rstrip("?!. ")


def _too_many(wait_s: float, what: str) -> HTTPException:
    secs = max(1, int(wait_s + 0.999))
    return HTTPException(status_code=429, detail=f"Too many {what}. Try again in {secs} s.",
                         headers={"Retry-After": str(secs)})


class ChatResponse(BaseModel):
    insight: str
    sql: str | None = None
    all_sql: list[str] = []
    table: dict[str, Any] | None = None
    chart: dict[str, Any] | None = None
    meta: dict[str, Any] = {}
    error: str | None = None


def create_app(llm: LLMClient | None = None) -> FastAPI:
    """App factory. Pass a custom `llm` (e.g. a fake in tests); otherwise Groq is used if a key is set."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "analyst.mcp_server"],
            cwd=str(config.PROJECT_ROOT),
            env={"DATASETS_DIR": str(config.DATASETS_DIR), "DB_PATH": str(config.DB_PATH)},
        )
        async with Client(params) as mcp:
            app.state.mcp = mcp
            app.state.sessions = {}
            app.state.answer_cache = TTLCache(config.ANSWER_CACHE_MAX, config.ANSWER_CACHE_TTL_S)
            app.state.chat_limiter = SlidingWindowLimiter(config.RATE_LIMIT_CHAT_PER_MIN)
            app.state.upload_limiter = SlidingWindowLimiter(config.RATE_LIMIT_UPLOAD_PER_MIN)
            chosen = llm or (GroqClient() if config.GROQ_API_KEY else None)
            app.state.llm_ready = chosen is not None
            app.state.agent = await AnalystAgent.create(chosen, mcp) if chosen else None
            yield

    app = FastAPI(title="MCP Data Analyst", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        tools = (await app.state.mcp.list_tools()).tools
        return {
            "status": "ok",
            "llm_ready": app.state.llm_ready,
            "model": config.GROQ_MODEL,
            "mcp_tools": [t.name for t in tools],
        }

    @app.get("/stats")
    async def stats() -> dict[str, Any]:
        """Counters for the answer cache and the rate limiters (handy for a demo or monitoring)."""
        return {
            "answer_cache": app.state.answer_cache.stats(),
            "chat_limiter": app.state.chat_limiter.stats(),
            "upload_limiter": app.state.upload_limiter.stats(),
            "sessions": len(app.state.sessions),
        }

    @app.get("/schema")
    async def schema(dataset_id: str = config.DEFAULT_DATASET) -> dict[str, Any]:
        """Schema of a dataset, fetched live through the MCP tools."""
        mcp = app.state.mcp
        listing = _structured(await mcp.call_tool("list_tables", {"dataset": dataset_id}))
        if "error" in listing:
            raise HTTPException(status_code=404, detail=listing["error"])
        out = []
        for t in listing["tables"]:
            d = _structured(await mcp.call_tool("describe_table", {"table": t["table"], "dataset": dataset_id}))
            out.append({"table": t["table"], "rows": t["rows"], "columns": d["columns"],
                        "foreign_keys": d["foreign_keys"]})
        return {"tables": out}

    # ------------------------------------------------------------------ datasets

    async def _read_limited(f: UploadFile) -> bytes:
        limit = config.MAX_UPLOAD_MB * 1024 * 1024
        data = await f.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(status_code=413, detail=f"'{f.filename}' is larger than {config.MAX_UPLOAD_MB} MB.")
        return data

    @app.get("/datasets")
    async def list_datasets() -> dict[str, Any]:
        return {"datasets": await run_in_threadpool(datasets.list_datasets)}

    @app.post("/datasets", status_code=201)
    async def upload_dataset(
        request: Request,
        files: list[UploadFile] = File(...),
        name: str = Form("", max_length=60),
        notes: str = Form("", max_length=1000),
        dayfirst: bool = Form(False),
    ) -> dict[str, Any]:
        """Upload CSV / TSV / XLSX files. Each call creates one new dataset."""
        wait = app.state.upload_limiter.check(request.client.host if request.client else "unknown")
        if wait:
            raise _too_many(wait, "uploads")
        raw = [(f.filename or "file", await _read_limited(f)) for f in files]
        try:
            return await run_in_threadpool(datasets.ingest, raw, name, notes, dayfirst)
        except datasets.DatasetError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/datasets/{dataset_id}")
    async def get_dataset(dataset_id: str) -> dict[str, Any]:
        try:
            return await run_in_threadpool(datasets.get_info, dataset_id)
        except datasets.DatasetError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.get("/datasets/{dataset_id}/suggestions")
    async def dataset_suggestions(dataset_id: str) -> dict[str, Any]:
        try:
            return {"questions": await run_in_threadpool(datasets.suggest_questions, dataset_id)}
        except datasets.DatasetError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.delete("/datasets/{dataset_id}")
    async def delete_dataset(dataset_id: str) -> dict[str, bool]:
        try:
            await run_in_threadpool(datasets.delete_dataset, dataset_id)
        except datasets.DatasetError as e:
            code = 400 if "sample" in str(e).lower() and "cannot" in str(e).lower() else 404
            raise HTTPException(status_code=code, detail=str(e))
        if app.state.agent:
            app.state.agent.forget_dataset(dataset_id)
        for key in [k for k in app.state.sessions if k.endswith(f"::{dataset_id}")]:
            app.state.sessions.pop(key, None)
        app.state.answer_cache.delete_matching(lambda k: k[0] == dataset_id)
        return {"deleted": True}

    @app.post("/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest) -> dict[str, Any]:
        agent: AnalystAgent | None = app.state.agent
        if agent is None:
            raise HTTPException(
                status_code=503,
                detail="GROQ_API_KEY is not set. Add it to the .env file and restart the server.",
            )

        try:
            await run_in_threadpool(datasets.db_path_for, req.dataset_id)
        except datasets.DatasetError as e:
            raise HTTPException(status_code=404, detail=str(e))

        sessions: dict[str, list[dict[str, str]]] = app.state.sessions
        history = sessions.setdefault(f"{req.session_id}::{req.dataset_id}", [])
        while len(sessions) > MAX_SESSIONS:
            sessions.pop(next(iter(sessions)))

        # Answer cache: only for the first question of a conversation (a follow-up depends on history).
        # A cache hit costs no LLM call, so it is also exempt from the rate limit.
        cache: TTLCache = app.state.answer_cache
        cache_key = _question_key(req.dataset_id, req.question)
        if not history:
            hit = cache.get(cache_key)
            if hit is not None:
                cached = copy.deepcopy(hit[0])
                cached["meta"] = {**cached.get("meta", {}), "cached": True, "cache_age_s": round(hit[1], 1)}
                history += [
                    {"role": "user", "content": req.question},
                    {"role": "assistant", "content": cached["insight"]},
                ]
                return cached

        wait = app.state.chat_limiter.check(req.session_id)
        if wait:
            raise _too_many(wait, "questions")

        result = await agent.ask(req.question, list(history), dataset=req.dataset_id)
        payload = result.to_dict()
        if not history and not result.error and result.insight:
            cache.set(cache_key, copy.deepcopy(payload))

        if not result.error and result.insight:
            history += [
                {"role": "user", "content": req.question},
                {"role": "assistant", "content": result.insight},
            ]
            del history[:-MAX_HISTORY_MESSAGES]
        return payload

    @app.delete("/sessions/{session_id}")
    async def clear_session(session_id: str) -> dict[str, bool]:
        keys = [k for k in app.state.sessions if k.startswith(f"{session_id}::")]
        for k in keys:
            app.state.sessions.pop(k, None)
        return {"cleared": bool(keys)}

    return app


app = create_app()
