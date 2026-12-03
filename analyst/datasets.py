"""Dataset registry + ingestion: lets the user bring ANY CSV / Excel data.

    upload (CSV / TSV / XLSX)  ->  clean names, fix dates & numbers  ->  one SQLite DB per dataset
                               ->  profile every column (types, ranges, categories, joins)
                               ->  the profile becomes the LLM's schema context

Layout on disk:   data/datasets/<dataset_id>/data.db   +   meta.json (name, notes, profile)
The built-in sample database is the dataset with id "sample".

Safety notes: dataset ids are validated against a strict pattern (no path tricks), files are
size/row/column limited, and every dataset is opened read-only by the query layer.
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from . import config

SAMPLE_ID = config.DEFAULT_DATASET
SAMPLE_NAME = "Sample e-commerce (Olist-style)"
ALLOWED_EXT = {".csv", ".tsv", ".txt", ".xlsx"}

_ID_RE = re.compile(r"^[a-z0-9_]{1,40}$")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")
_NUM_TEXT = re.compile(r"^[-+]?[₹$€£]?\s?\d[\d,]*(\.\d+)?$")
_PLAIN_NUM = r"[-+]?\d+(\.\d+)?([eE][-+]?\d+)?"
_LEADING_ZERO = r"[-+]?0\d"

_SQL_RESERVED = {
    "all", "and", "as", "asc", "by", "case", "check", "create", "default", "delete", "desc",
    "distinct", "drop", "end", "from", "group", "having", "in", "index", "insert", "into", "is",
    "join", "key", "left", "limit", "not", "null", "offset", "on", "or", "order", "primary",
    "references", "right", "select", "set", "table", "to", "transaction", "union", "update",
    "using", "values", "when", "where", "with",
}

SAMPLE_NOTES = """- Orders span 2023-01-01 to 2024-12-31. For "latest", "recent" or "last N months", count back from 2024-12-31, NOT from today's date.
- Revenue = SUM(order_items.price). Exclude order_status = 'canceled' unless asked. Freight is separate (freight_value).
- Delivery delay in days = julianday(order_delivered_customer_date) - julianday(order_estimated_delivery_date). An order is late when that is > 0. Only delivered orders have a delivered date.
- Currency is Brazilian real (R$)."""

SAMPLE_QUESTIONS = [
    "Top 5 product categories by revenue",
    "Monthly revenue trend for 2024",
    "Which product category is declining in the last 6 months?",
    "Revenue share by customer state",
    "Which states have the most late deliveries?",
    "Average order value by month in 2024",
]


class DatasetError(ValueError):
    """A problem with a dataset or an upload. The message is safe to show to the user."""


# --------------------------------------------------------------------------- ids and paths

def validate_id(dataset_id: str) -> str:
    if not isinstance(dataset_id, str) or not _ID_RE.fullmatch(dataset_id):
        raise DatasetError("Invalid dataset id.")
    return dataset_id


def _dir_for(dataset_id: str) -> Path:
    return config.DATASETS_DIR / validate_id(dataset_id)


def db_path_for(dataset_id: str) -> Path:
    """Path of the SQLite file for a dataset id. Raises DatasetError if it does not exist."""
    validate_id(dataset_id)
    if dataset_id == SAMPLE_ID:
        if not config.DB_PATH.exists():
            raise DatasetError("The sample database is missing. Run: python data/generate_data.py")
        return config.DB_PATH
    path = _dir_for(dataset_id) / "data.db"
    if not path.exists():
        raise DatasetError(f"Unknown dataset '{dataset_id}'.")
    return path


def _load_meta(dataset_id: str) -> dict[str, Any]:
    path = _dir_for(dataset_id) / "meta.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise DatasetError(f"Dataset '{dataset_id}' is damaged or missing.") from e


# --------------------------------------------------------------------------- name cleaning

def _clean_name(raw: Any, fallback: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(raw).strip()).strip("_").lower()
    if not s:
        s = fallback
    if s[0].isdigit():
        s = f"c_{s}"
    s = s[:50]
    return f"{s}_" if s in _SQL_RESERVED else s


def _unique(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        if n in seen:
            seen[n] += 1
            out.append(f"{n}_{seen[n]}")
        else:
            seen[n] = 1
            out.append(n)
    return out


# --------------------------------------------------------------------------- value cleaning

_ISO_FORMATS = ["ISO8601", "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M:%S", "%Y/%m/%d", "%Y.%m.%d"]
_DAY_FORMATS = [
    "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y", "%d-%m-%Y %H:%M:%S", "%d-%m-%Y %H:%M",
    "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y", "%d %b %Y", "%d-%b-%Y", "%d %B %Y",
]
_MONTH_FORMATS = [
    "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%m/%d/%Y", "%m-%d-%Y %H:%M:%S", "%m-%d-%Y",
    "%m/%d/%y", "%m-%d-%y", "%b %d, %Y", "%b %d %Y", "%B %d, %Y",
]


def _format_dates(parsed: pd.Series) -> pd.Series:
    """datetime series -> ISO text. Date only if no row has a time of day."""
    valid = parsed.dropna()
    has_time = bool((valid.dt.normalize() != valid).any()) if len(valid) else False
    return parsed.dt.strftime("%Y-%m-%d %H:%M:%S" if has_time else "%Y-%m-%d")


def _convert_date_column(s: pd.Series, dayfirst: bool) -> tuple[pd.Series | None, str | None]:
    """Detect a text column of dates and convert it to ISO text. Returns (series, warning)."""
    text = s.dropna().astype(str).str.strip()
    text = text[text != ""]
    if text.empty:
        return None, None
    sample = text.head(300)
    if not (sample.str.contains(r"\d").mean() >= 0.9
            and sample.str.contains(r"[-/.]|[A-Za-z]{3}").mean() >= 0.9
            and sample.str.len().min() >= 6):
        return None, None

    ordered = _ISO_FORMATS + (_DAY_FORMATS + _MONTH_FORMATS if dayfirst else _MONTH_FORMATS + _DAY_FORMATS)
    rates = {f: pd.to_datetime(sample, format=f, errors="coerce").notna().mean() for f in ordered}
    best = max(rates.values())
    if best < 0.95:
        return None, None
    fmt = next(f for f in ordered if rates[f] == best)

    full = s.astype(str).str.strip().where(s.notna())
    parsed = pd.to_datetime(full, format=fmt, errors="coerce")
    if parsed.notna().sum() < 0.95 * s.notna().sum():
        return None, None

    warning = None
    if fmt in _DAY_FORMATS + _MONTH_FORMATS:
        other = _MONTH_FORMATS if fmt in _DAY_FORMATS else _DAY_FORMATS
        if any(rates[f] == best for f in other):
            order = "day/month" if fmt in _DAY_FORMATS else "month/day"
            warning = (f"Dates like '{sample.iloc[0]}' could be day/month or month/day; "
                       f"they were read as {order}. Re-upload with the day-first option if that is wrong.")
    return _format_dates(parsed), warning


def _coerce_numeric_text(s: pd.Series) -> pd.Series | None:
    """'1,200' / '$45.50' stored as text -> numbers. Only when the text clearly is numeric."""
    vals = s.dropna().astype(str).str.strip()
    if vals.empty or vals.str.match(_NUM_TEXT).mean() < 0.9:
        return None
    if not vals.str.contains(r"[,₹$€£]").any():
        return None
    cleaned = s.astype(str).str.replace(r"[,₹$€£\s]", "", regex=True).where(s.notna())
    return pd.to_numeric(cleaned, errors="coerce")


def _infer_numeric(s: pd.Series) -> pd.Series | None:
    """Text column that is entirely plain numbers -> numeric. Keeps IDs like '00123' as text."""
    vals = s.dropna()
    if vals.empty or not vals.str.fullmatch(_PLAIN_NUM).all() or vals.str.match(_LEADING_ZERO).any():
        return None
    return pd.to_numeric(s.astype(object).where(s.notna(), float("nan")))


def _clean_frame(df: pd.DataFrame, dayfirst: bool, warnings: list[str], renamed: list[str]) -> pd.DataFrame | None:
    df = df.dropna(how="all").dropna(axis=1, how="all")
    if df.empty:
        return None

    new = _unique([_clean_name(c, f"col_{i + 1}") for i, c in enumerate(df.columns)])
    for old, n in zip(df.columns, new):
        if str(old) != n and len(renamed) < 3:
            renamed.append(f"'{old}' -> '{n}'")
    df = df.copy()
    df.columns = new

    for c in list(df.columns):
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            df[c] = s.astype(int)
        elif pd.api.types.is_datetime64_any_dtype(s):
            df[c] = _format_dates(s)
        elif not pd.api.types.is_numeric_dtype(s):
            s = s.astype("string").str.strip()
            s = s.where(s != "")
            as_num = _coerce_numeric_text(s)
            if as_num is None:
                as_num = _infer_numeric(s)
            if as_num is not None:
                df[c] = as_num
                continue
            as_date, warn = _convert_date_column(s, dayfirst)
            if as_date is not None:
                df[c] = as_date
                if warn and warn not in warnings:
                    warnings.append(warn)
            else:
                df[c] = s
    return df


# --------------------------------------------------------------------------- reading files

def _read_csv(data: bytes, filename: str) -> pd.DataFrame:
    text = None
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    try:
        sep = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|").delimiter
    except csv.Error:
        sep = "\t" if filename.lower().endswith(".tsv") else ","
    try:
        # dtype=str: read everything as text first, so IDs like 00123 keep their zeros; numbers are inferred later
        return pd.read_csv(io.StringIO(text), sep=sep, dtype=str, on_bad_lines="skip")
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
        raise DatasetError(f"'{filename}' could not be read as a table: {str(e)[:120]}") from e


def _read_excel(data: bytes, filename: str) -> dict[str, pd.DataFrame]:
    try:
        return pd.read_excel(io.BytesIO(data), sheet_name=None)
    except Exception as e:  # openpyxl raises many different errors for broken files
        raise DatasetError(f"'{filename}' could not be read as an Excel file.") from e


# --------------------------------------------------------------------------- profiling

def _numeric_type(decl: str) -> bool:
    u = decl.upper()
    return any(k in u for k in ("INT", "REAL", "FLOA", "DOUB", "NUM", "DEC"))


def _profile_column(con: sqlite3.Connection, table: str, col: str, ctype: str, pk: bool) -> dict[str, Any]:
    nulls, distinct, mn, mx = con.execute(
        f'SELECT COUNT(*) - COUNT("{col}"), COUNT(DISTINCT "{col}"), MIN("{col}"), MAX("{col}") FROM "{table}"'
    ).fetchone()
    out: dict[str, Any] = {
        "name": col, "type": ctype or "TEXT", "primary_key": bool(pk),
        "nulls": nulls, "distinct": distinct,
    }
    if _numeric_type(ctype or ""):
        out["min"], out["max"] = mn, mx
    elif mn is not None and _ISO_DATE.match(str(mn)) and _ISO_DATE.match(str(mx)):
        out["date_range"] = [str(mn), str(mx)]
    elif 0 < distinct <= 12:
        rows = con.execute(
            f'SELECT "{col}", COUNT(*) n FROM "{table}" WHERE "{col}" IS NOT NULL GROUP BY 1 ORDER BY n DESC LIMIT 12'
        ).fetchall()
        out["values"] = [str(r[0])[:30] for r in rows]
    elif distinct > 0:
        rows = con.execute(f'SELECT DISTINCT "{col}" FROM "{table}" WHERE "{col}" IS NOT NULL LIMIT 3').fetchall()
        out["examples"] = [str(r[0])[:30] for r in rows]
    return out


def _singular(name: str) -> str:
    return name[:-1] if name.endswith("s") else name


def _overlap(con: sqlite3.Connection, a: str, ca: str, b: str, cb: str) -> float:
    n, hit = con.execute(
        f'SELECT COUNT(*), COALESCE(SUM(x IN (SELECT "{cb}" FROM "{b}")), 0) '
        f'FROM (SELECT DISTINCT "{ca}" AS x FROM "{a}" WHERE "{ca}" IS NOT NULL LIMIT 1000)'
    ).fetchone()
    return hit / n if n else 0.0


def _find_joins(con: sqlite3.Connection, tables: list[dict[str, Any]]) -> list[str]:
    """Declared foreign keys first, then guesses from matching column names + value overlap."""
    found: dict[frozenset, str] = {}
    for t in tables:
        for fk in con.execute(f'PRAGMA foreign_key_list("{t["table"]}")').fetchall():
            if fk[4]:
                found[frozenset({(t["table"], fk[3]), (fk[2], fk[4])})] = f'{t["table"]}.{fk[3]} = {fk[2]}.{fk[4]}'

    if 2 <= len(tables) <= 30:
        cols = {t["table"]: {c["name"]: c for c in t["columns"]} for t in tables}
        rows = {t["table"]: t["rows"] for t in tables}
        for a in cols:
            for b in cols:
                if a == b:
                    continue
                for ca, ia in cols[a].items():
                    if ca in cols[b] and ca != "id":
                        cb = ca
                    elif ca.endswith("_id") and "id" in cols[b] and _singular(b) == ca[:-3]:
                        cb = "id"
                    else:
                        continue
                    key = frozenset({(a, ca), (b, cb)})
                    ib = cols[b][cb]
                    if key in found or "REAL" in ia["type"].upper() or "REAL" in ib["type"].upper():
                        continue
                    uniq_a = rows[a] > 0 and ia["distinct"] == rows[a]
                    uniq_b = rows[b] > 0 and ib["distinct"] == rows[b]
                    if not (uniq_a or uniq_b or ca.endswith(("id", "key", "code"))):
                        continue
                    if _overlap(con, a, ca, b, cb) >= 0.5:
                        found[key] = f"{b}.{cb} = {a}.{ca}" if uniq_a and not uniq_b else f"{a}.{ca} = {b}.{cb}"
    return list(found.values())[:30]


def compute_profile(db_path: Path | str) -> dict[str, Any]:
    path = Path(db_path)
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        tables = []
        names = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        for t in names:
            n = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            cols = [
                _profile_column(con, t, c[1], c[2], c[5])
                for c in con.execute(f'PRAGMA table_info("{t}")').fetchall()
            ]
            tables.append({"table": t, "rows": n, "columns": cols})
        return {"tables": tables, "joins": _find_joins(con, tables)}
    finally:
        con.close()


_PROFILE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def get_profile(dataset_id: str) -> dict[str, Any]:
    path = db_path_for(dataset_id)
    if dataset_id != SAMPLE_ID:
        meta = _load_meta(dataset_id)
        if "profile" in meta:
            return meta["profile"]
    mtime = path.stat().st_mtime
    cached = _PROFILE_CACHE.get(str(path))
    if cached and cached[0] == mtime:
        return cached[1]
    prof = compute_profile(path)
    _PROFILE_CACHE[str(path)] = (mtime, prof)
    return prof


# --------------------------------------------------------------------------- public info

def _info(dataset_id: str, name: str, notes: str, created: str | None, profile: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": dataset_id,
        "name": name,
        "notes": notes,
        "created": created,
        "tables": [
            {"table": t["table"], "rows": t["rows"],
             "columns": [{"name": c["name"], "type": c["type"]} for c in t["columns"]]}
            for t in profile["tables"]
        ],
        "joins": profile["joins"],
    }


def get_info(dataset_id: str) -> dict[str, Any]:
    prof = get_profile(dataset_id)  # also validates that the dataset exists
    if dataset_id == SAMPLE_ID:
        return _info(SAMPLE_ID, SAMPLE_NAME, SAMPLE_NOTES, None, prof)
    meta = _load_meta(dataset_id)
    return _info(dataset_id, meta["name"], meta.get("notes", ""), meta.get("created"), prof)


def list_datasets() -> list[dict[str, Any]]:
    out = []
    if config.DB_PATH.exists():
        out.append(get_info(SAMPLE_ID))
    uploaded = []
    root = config.DATASETS_DIR
    if root.exists():
        for d in root.iterdir():
            if d.is_dir() and _ID_RE.fullmatch(d.name) and d.name != SAMPLE_ID and (d / "data.db").exists():
                try:
                    uploaded.append(get_info(d.name))
                except DatasetError:
                    continue
    uploaded.sort(key=lambda i: i.get("created") or "", reverse=True)
    return out + uploaded


def delete_dataset(dataset_id: str) -> None:
    if validate_id(dataset_id) == SAMPLE_ID:
        raise DatasetError("The sample dataset cannot be deleted.")
    target = _dir_for(dataset_id)
    root = config.DATASETS_DIR.resolve()
    if not target.exists() or not target.resolve().is_relative_to(root):
        raise DatasetError(f"Unknown dataset '{dataset_id}'.")
    shutil.rmtree(target)
    _PROFILE_CACHE.pop(str(target / "data.db"), None)


# --------------------------------------------------------------------------- suggestions

def suggest_questions(dataset_id: str) -> list[str]:
    """Starter questions built from the schema (no LLM call, so it is instant and free)."""
    if validate_id(dataset_id) == SAMPLE_ID:
        return list(SAMPLE_QUESTIONS)

    prof = get_profile(dataset_id)
    out: list[str] = []

    def add(q: str) -> None:
        if q not in out:
            out.append(q)

    for t in sorted(prof["tables"], key=lambda t: -t["rows"])[:3]:
        name, rows = t["table"], t["rows"]
        cols = t["columns"]
        dates = [c for c in cols if "date_range" in c]
        cats = [c for c in cols if "values" in c or (c["type"].upper() == "TEXT" and 2 <= c["distinct"] <= 30
                                                      and "date_range" not in c)]
        nums = [c for c in cols if _numeric_type(c["type"]) and not c["primary_key"]
                and not c["name"].endswith(("id", "key", "code"))
                and (c["type"].upper() == "REAL" or c["distinct"] != rows)]
        if nums and cats:
            add(f"Which {cats[0]['name']} has the highest total {nums[0]['name']} in {name}?")
            add(f"Show the share of total {nums[0]['name']} by {cats[0]['name']} in {name}")
        if nums and dates:
            add(f"Show the monthly trend of total {nums[0]['name']} in {name}")
        if cats and not nums:
            add(f"How many rows are there for each {cats[0]['name']} in {name}?")
        if len(nums) >= 2:
            add(f"Is there a relationship between {nums[0]['name']} and {nums[1]['name']} in {name}?")
        if nums:
            add(f"What are the average, minimum and maximum {nums[0]['name']} in {name}?")
        if dates:
            add(f"What date range does {name} cover, and how many records per year?")
    add("How many rows does each table have?")
    add("Give me a short overview of this dataset")
    return out[:6]


# --------------------------------------------------------------------------- ingestion

def _write_table(con: sqlite3.Connection, table: str, df: pd.DataFrame) -> None:
    types = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_integer_dtype(s):
            types.append("INTEGER")
        elif pd.api.types.is_float_dtype(s):
            types.append("REAL")
        else:
            types.append("TEXT")
    cols_sql = ", ".join('"%s" %s' % (c, t) for c, t in zip(df.columns, types))
    con.execute('CREATE TABLE "%s" (%s)' % (table, cols_sql))
    marks = ",".join("?" * len(df.columns))
    obj = df.astype(object).where(df.notna(), None)
    for start in range(0, len(obj), 20_000):
        chunk = obj.iloc[start:start + 20_000]
        con.executemany('INSERT INTO "%s" VALUES (%s)' % (table, marks), chunk.itertuples(index=False, name=None))


def ingest(
    files: list[tuple[str, bytes]],
    name: str = "",
    notes: str = "",
    dayfirst: bool = False,
) -> dict[str, Any]:
    """Turn uploaded files into a new dataset. Returns its info plus a list of warnings."""
    if not files:
        raise DatasetError("No files received.")
    if len(files) > config.MAX_UPLOAD_FILES:
        raise DatasetError(f"At most {config.MAX_UPLOAD_FILES} files can be uploaded at once.")

    warnings: list[str] = []
    renamed: list[str] = []
    tables: list[tuple[str, pd.DataFrame]] = []
    stems: list[str] = []
    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024

    for filename, data in files:
        filename = Path(filename).name or "file"
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXT:
            raise DatasetError(f"'{filename}': only CSV, TSV and XLSX files are supported.")
        if len(data) > max_bytes:
            raise DatasetError(f"'{filename}' is larger than {config.MAX_UPLOAD_MB} MB.")
        if not data.strip():
            raise DatasetError(f"'{filename}' is empty.")

        stem = Path(filename).stem
        stems.append(stem)
        if ext == ".xlsx":
            sheets = _read_excel(data, filename)
            frames = [(f"{stem}_{sh}" if len(sheets) > 1 else stem, df) for sh, df in sheets.items()]
        else:
            frames = [(stem, _read_csv(data, filename))]

        for label, df in frames:
            clean = _clean_frame(df, dayfirst, warnings, renamed)
            if clean is None:
                warnings.append(f"'{label}' has no data rows and was skipped.")
                continue
            if len(clean) > config.MAX_TABLE_ROWS:
                raise DatasetError(f"'{label}' has {len(clean):,} rows; the limit is {config.MAX_TABLE_ROWS:,}.")
            if len(clean.columns) > config.MAX_TABLE_COLUMNS:
                raise DatasetError(f"'{label}' has {len(clean.columns)} columns; the limit is {config.MAX_TABLE_COLUMNS}.")
            tables.append((_clean_name(label, "table"), clean))

    if not tables:
        raise DatasetError("The uploaded files contain no data rows.")
    table_names = _unique([t for t, _ in tables])
    tables = [(n, df) for n, (_, df) in zip(table_names, tables)]
    if renamed:
        warnings.append("Column names were cleaned for SQL, e.g. " + ", ".join(renamed) + ".")

    display = name.strip()[:60] or ", ".join(stems)[:60]
    dataset_id = f"{_clean_name(display, 'data')[:24].strip('_') or 'data'}_{uuid.uuid4().hex[:6]}"
    config.DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = config.DATASETS_DIR / f"{dataset_id}.tmp"
    final = config.DATASETS_DIR / dataset_id
    try:
        tmp.mkdir()
        con = sqlite3.connect(tmp / "data.db")
        try:
            for tname, df in tables:
                _write_table(con, tname, df)
            con.commit()
        finally:
            con.close()
        profile = compute_profile(tmp / "data.db")
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        meta = {
            "id": dataset_id, "name": display, "notes": notes.strip()[:1000], "created": created,
            "source_files": [f for f, _ in files], "warnings": warnings, "profile": profile,
        }
        (tmp / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        tmp.rename(final)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    return {**_info(dataset_id, display, meta["notes"], created, profile), "warnings": warnings}
