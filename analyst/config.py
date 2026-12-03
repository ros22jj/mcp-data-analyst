"""Central settings. Everything can be overridden with environment variables / .env."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DB_PATH = Path(os.getenv("DB_PATH", PROJECT_ROOT / "data" / "ecommerce.db"))
if not DB_PATH.is_absolute():
    DB_PATH = PROJECT_ROOT / DB_PATH

DATASETS_DIR = Path(os.getenv("DATASETS_DIR", PROJECT_ROOT / "data" / "datasets"))
if not DATASETS_DIR.is_absolute():
    DATASETS_DIR = PROJECT_ROOT / DATASETS_DIR
DEFAULT_DATASET = "sample"  # id of the built-in e-commerce database (DB_PATH)

# Upload limits (any-dataset feature)
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))        # per file
MAX_UPLOAD_FILES = int(os.getenv("MAX_UPLOAD_FILES", "10"))
MAX_TABLE_ROWS = int(os.getenv("MAX_TABLE_ROWS", "300000"))
MAX_TABLE_COLUMNS = int(os.getenv("MAX_TABLE_COLUMNS", "100"))
SCHEMA_PROMPT_BUDGET = 7000  # max characters of schema text put in the system prompt

# Caching and rate limits (0 turns a feature off)
ANSWER_CACHE_TTL_S = float(os.getenv("ANSWER_CACHE_TTL_S", "900"))        # same first question -> no LLM call
ANSWER_CACHE_MAX = int(os.getenv("ANSWER_CACHE_MAX", "200"))
QUERY_CACHE_TTL_S = float(os.getenv("QUERY_CACHE_TTL_S", "300"))          # same SQL on unchanged DB -> no DB work
QUERY_CACHE_MAX = int(os.getenv("QUERY_CACHE_MAX", "128"))
RATE_LIMIT_CHAT_PER_MIN = int(os.getenv("RATE_LIMIT_CHAT_PER_MIN", "12"))     # per session, cache hits are free
RATE_LIMIT_UPLOAD_PER_MIN = int(os.getenv("RATE_LIMIT_UPLOAD_PER_MIN", "6"))  # per client

MAX_ROWS = int(os.getenv("MAX_ROWS", "200"))
QUERY_TIMEOUT_SECONDS = float(os.getenv("QUERY_TIMEOUT_SECONDS", "5"))

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# How many result rows are shown to the LLM (the UI still gets up to MAX_ROWS).
# Keeping this small saves tokens, which matters on Groq's free tier.
LLM_PREVIEW_ROWS = 25
MAX_AGENT_STEPS = 8
