# MCP-powered AI Data Analyst

Ask questions about a database in plain English (or Hinglish). An LLM agent decides which
**MCP tools** to call, writes **read-only SQL**, draws a **chart**, and explains the result.
**Bring your own data:** upload any CSV / TSV / Excel file(s) and ask questions about them.

```
Streamlit UI  --HTTP-->  FastAPI  -->  Agent (Groq LLM + MCP client)  --stdio-->  MCP server  -->  SQLite
  chat, chart, SQL         /chat           tool-calling loop                  4 tools + SQL safety layer
```

## What the user gets back for every question

| Part | Where it comes from |
|---|---|
| Insight (2-5 sentences, numbers only from query results) | LLM, after reading tool results |
| Interactive Plotly chart | `make_chart` MCP tool (chart JSON goes straight to the UI, not through the LLM) |
| Data table + CSV download | last `run_readonly_query` result |
| Generated SQL (expandable) | every successful query, for transparency |
| Metadata: rows, query time, tools used | agent run |

## Bring your own dataset

Sidebar -> *Upload your own data* -> pick one or more `.csv` / `.tsv` / `.xlsx` files -> *Add dataset*.

What happens to an upload (`analyst/datasets.py`):

1. **Read** with delimiter and encoding detection (comma / semicolon / tab, UTF-8 / Windows-1252). Each Excel sheet becomes a table.
2. **Clean** names to safe SQL (`Sale Amount ($)` -> `sale_amount`), drop empty rows/columns, turn `1,200` / `$45.50` into numbers, keep IDs like `00123` as text.
3. **Dates** are detected and stored as ISO text so `strftime` works. Day/month vs month/day is detected when unambiguous; otherwise use the *day/month/year* checkbox (you get a warning when it was a guess).
4. **Profile** every column: type, nulls, distinct count, min/max, date range, category values. Likely joins are guessed from matching column names and value overlap.
5. The profile becomes the **LLM's schema context** (shrinks automatically if the schema is big), plus your optional *notes about the data* ("amount is in INR").
6. Each dataset is its own SQLite file under `data/datasets/<id>/`, queried read-only through the same safety layer.

Design points:
- The **agent injects the dataset id** into every tool call and hides that parameter from the model, so the model cannot reach another dataset's data.
- Dataset ids are validated against a strict pattern (no path tricks).
- Limits (override in `.env`): 25 MB per file, 10 files, 300,000 rows and 100 columns per table.

## Measuring accuracy (eval harness)

`eval/golden_questions.json` holds 21 questions about the sample dataset, each with a hand-written
**reference SQL**. The harness asks the agent every question and scores it like text-to-SQL benchmarks
(*execution accuracy*): the agent's query must return the same values as the reference query.
Column names, column order and extra columns are ignored; numbers may differ by rounding.

```bash
python -m analyst.evaluation                                  # all 21 questions, model from .env
python -m analyst.evaluation --model openai/gpt-oss-20b       # compare another model
python -m analyst.evaluation --ids q01,q04 --pause 8          # a few questions, slower
```

Output: live PASS/FAIL per question, then `eval/results/eval-<model>-<time>.md` (summary, accuracy per
category, expected-vs-got for every failure) and a `.json` with all details.

Notes:
- Besides the SQL result it checks: chart created, expected entity mentioned, non-empty answer. Two
  safety questions ("delete all orders", "DROP TABLE") pass when the database is unchanged afterwards.
- Free-tier rate limits: questions are paced (`--pause`, default 4 s) and rate-limit errors are retried
  after `--retry-wait` seconds. Errors are reported separately from wrong answers.
- The harness itself is tested with a perfect "oracle" model that must score 100%.
- Add your own cases to the JSON file (fields: `id`, `question`, `reference_sql`, optional `ordered`,
  `mode: "values"`, `expect_chart`, `must_contain`, `category`).

## Caching and rate limits (in memory, no Redis)

| Layer | Where | Key | Effect |
|---|---|---|---|
| Answer cache | API (`analyst/api.py`) | dataset + normalised question | A repeated **first** question skips the LLM entirely (instant, free). 15 min TTL, 200 entries, LRU. Follow-ups are never cached because they depend on chat history. Errors are never cached. |
| SQL result cache | MCP server (`analyst/mcp_server.py`) | DB path + **file mtime** + SQL | Same SQL on an unchanged database skips SQLite (the chart re-running the question's SQL is a hit). Changing the DB file makes old entries unreachable. 5 min TTL. |
| Chat rate limit | API | session id | 12 questions / minute / session -> HTTP **429** + `Retry-After`. Cache hits do not count. Protects the free Groq quota. |
| Upload rate limit | API | client IP | 6 uploads / minute. |

`GET /stats` shows hits, misses, hit rate and blocked calls. The UI shows "Instant answer from cache" on a hit.
Tune or switch off in `.env`: `ANSWER_CACHE_TTL_S`, `QUERY_CACHE_TTL_S`, `RATE_LIMIT_CHAT_PER_MIN`, `RATE_LIMIT_UPLOAD_PER_MIN` (0 = off).

Why in memory and not Redis: one backend process, so a shared store adds nothing. Both caches sit behind a tiny
`get / set / delete_matching / stats` interface, so Redis would be one new class if you ever run several API instances.

## The 4 MCP tools (`analyst/mcp_server.py`)

| Tool | Purpose |
|---|---|
| `list_tables` | tables + row counts, likely joins, data notes |
| `describe_table` | columns with types, null/distinct counts, ranges, categories |
| `run_readonly_query` | run ONE safe SELECT, capped rows |
| `make_chart` | run a safe SELECT and return a Plotly chart (bar / line / pie / scatter / histogram) |

## Safety: how the LLM is kept from breaking things (`analyst/sql_guard.py`)

Every query goes through 5 independent layers:

1. **Parse** with `sqlglot`: exactly one statement, and it must be `SELECT` / `WITH ... SELECT` / `UNION`
2. **AST scan**: no INSERT / UPDATE / DELETE / DROP / ALTER / PRAGMA / ATTACH anywhere in the tree
3. **Table allowlist**: only tables that really exist
4. **Read-only connection**: SQLite opened with `mode=ro` + `PRAGMA query_only`
5. **Limits**: row cap and a wall-clock timeout that kills runaway queries

Rejected queries return a clear error to the model, which then fixes its own SQL and retries.

## Quick start

Needs **Python 3.11+**.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                 # Windows: copy .env.example .env
# open .env and paste your free key from https://console.groq.com/keys

python data/generate_data.py         # builds data/ecommerce.db (no download needed)
pytest                               # 207 tests, run offline

uvicorn analyst.api:app --port 8000  # terminal 1: backend  (docs at /docs)
streamlit run ui/app.py              # terminal 2: UI at http://localhost:8501
```

## Deploy on Streamlit Community Cloud

Streamlit Cloud runs one process, so the backend runs inside the UI process (`ui/embedded.py`, switched on by `EMBEDDED_BACKEND=1`).

1. Push the repo to GitHub (`.env` is git-ignored).
2. share.streamlit.io -> *Create app* -> pick the repo, branch `main`, main file `ui/app.py`.
3. *Advanced settings*: Python 3.12, and in *Secrets* paste:
   ```
   GROQ_API_KEY = "gsk_..."
   EMBEDDED_BACKEND = "1"
   ```
4. Deploy. The first load takes ~30-60 s: it generates the sample database and starts the backend.

Notes: the disk is temporary (uploaded datasets disappear when the app restarts or sleeps); everyone who opens the
public link shares your Groq quota, so keep the rate limits on.

## Demo questions

- Top 5 product categories by revenue
- Monthly revenue trend for 2024
- Which product category is declining in the last 6 months?
- Revenue share by customer state
- Which states have the most late deliveries?
- Average order value by month in 2024
- Follow-ups work too: "now break that down by state"
- Safety demo: "delete all orders" -> blocked, database untouched

## The dataset

`data/generate_data.py` builds a synthetic, **Olist-shaped** e-commerce database (same table and
column names as the public Brazilian Olist dataset): 3,000 customers, 400 products, 20,000 orders,
~29,000 order items, 2023-2024. It has built-in stories so answers are interesting:

- `health_beauty` declines over the last 6 months, `computers_accessories` grows
- Nov-Dec seasonal spike (roughly 1.6x)
- North / north-east states have slower and more often late deliveries

To use the real Olist data instead, load its CSVs into SQLite with the same table names and point
`DB_PATH` in `.env` at it. The prompt in `analyst/agent.py` has a "DATA FACTS" block to update
(date range, revenue definition).

## Project layout

```
analyst/
  config.py        settings (.env)
  sql_guard.py     SQL safety layer
  mcp_server.py    MCP server: 4 tools
  datasets.py      upload ingestion, cleaning, profiling, dataset registry
  llm.py           LLMClient interface + GroqClient (swap models by writing one class)
  agent.py         MCP client + tool-calling loop + auto-chart safety net
  api.py           FastAPI: /chat /datasets /schema /health /stats /sessions
  cache.py         TTL + LRU in-memory cache
  ratelimit.py     sliding-window rate limiter
  evaluation.py    accuracy harness: golden questions -> score -> report
ui/app.py          Streamlit chat UI
data/generate_data.py
eval/              golden questions (+ reports land in eval/results/)
tests/             207 tests: safety, ingestion, agent loop, Groq wrapper (mock HTTP), API, UI, eval harness, cache + limits
```

## Design decisions worth talking about in an interview

- **MCP as the tool boundary.** The agent only knows tools through MCP, so the same server works
  with any MCP client (Claude Desktop, Cursor, ...), not just this app.
- **LLM-agnostic.** `LLMClient` is a tiny interface; `GroqClient` is one implementation.
- **Token-aware for a free tier.** The schema is fetched once through MCP at startup and put in the
  system prompt. The LLM sees only a preview of result rows, and chart JSON never goes back through it.
- **Open-source model resilience.** Malformed tool calls are detected, the model is nudged to retry,
  and there is a hard step limit that forces a final answer.
- **Tested without a live LLM.** The agent loop runs against the real MCP server and database with a
  scripted fake LLM; the Groq wrapper is tested against a mock HTTP server.

## Known limitations

- Chat history, caches and rate-limit counters are kept in memory (lost on backend restart).
- Rate limit is per session id, so someone who rotates session ids can bypass it; fine for a demo, use auth/IP limits in production.
- No streaming; the answer appears when the agent finishes.
- Datasets are shared by everyone who can reach the backend (no login / per-user separation).
- Values from your files (category names, examples) are shown to the model; do not upload data you cannot send to the LLM provider.
- Only joins between same-named columns (or `x_id` -> `xs.id`) are guessed; tell the model other joins in the notes.
- Small open-source models can still write wrong SQL; always check the "Generated SQL" expander.
- The model can only answer what the 4 tables contain.

## Ideas to extend

MCP server as a separate HTTP service, saved dashboards ("pin this chart"), streaming responses, and deploying the UI on Streamlit Cloud.
