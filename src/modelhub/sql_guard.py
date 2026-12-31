"""
src/modelhub/sql_guard.py
-------------------------
Defense-in-depth read-only SQL validator and executor for Rank 7 (NL-to-SQL).

Enforces:
  - SELECT / read-only WITH queries only
  - Single statement only (no ';', no '--', no '/* */')
  - Strict blocklist for DDL/DML/admin keywords and system tables
  - Table allowlist verified against the ModelHub schema
  - Automatic LIMIT injection and upper-bound capping
  - SQLite URI read-only mode (?mode=ro) + progress-handler timeout
"""

from pathlib import Path
import re
import sqlite3
import time
from typing import Any

DEFAULT_DB_PATH = Path("data/history.sqlite")
DEFAULT_MAX_ROWS = 100
ABSOLUTE_MAX_ROWS = 200
DEFAULT_TIMEOUT_SEC = 5.0

ALLOWED_TABLES = frozenset(
    {
        "stocks",
        "daily_prices",
        "predictions",
        "pipeline_runs",
        "market_anomalies",
    }
)

_FORBIDDEN_KEYWORDS = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|REPLACE|"
    r"ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|GRANT|REVOKE|EXEC|EXECUTE|"
    r"CALL|LOAD_EXTENSION|INTO\s+OUTFILE|UNION"
    r")\b",
    re.IGNORECASE,
)

_SYSTEM_TABLES = re.compile(
    r"\b(sqlite_master|sqlite_schema|sqlite_temp_master|sqlite_stat\d*|"
    r"information_schema|performance_schema|mysql\.|pg_catalog)\b",
    re.IGNORECASE,
)

_TABLE_REF_RE = re.compile(
    r"\b(?:FROM|JOIN)\s+([`\"\[]?[A-Za-z_][A-Za-z0-9_.]*[`\"\]]?)",
    re.IGNORECASE,
)

_LIMIT_RE = re.compile(r"\bLIMIT\s+(\d+)\b", re.IGNORECASE)


def validate_select_sql(
    sql: str,
    max_rows: int = DEFAULT_MAX_ROWS,
    allowed_tables: frozenset[str] = ALLOWED_TABLES,
) -> tuple[bool, str, str]:
    """
    Validate a SQL query for strict read-only execution.

    Returns:
        (is_valid, normalized_sql_or_empty, error_message_or_empty)
    """
    if not sql or not isinstance(sql, str):
        return False, "", "SQL query must be a non-empty string."

    cleaned = sql.strip()
    if not cleaned:
        return False, "", "SQL query must be a non-empty string."

    # Block SQL comments (often used to obfuscate injection payloads)
    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        return False, "", "SQL comments are not permitted."

    # Allow at most one trailing semicolon; reject multiple statements
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        return False, "", "Multiple SQL statements are not permitted."

    # Must begin with SELECT or WITH
    first_word = cleaned.split(None, 1)[0].upper()
    if first_word not in ("SELECT", "WITH"):
        return False, "", "Only read-only SELECT queries are allowed."

    # Block forbidden keywords
    match = _FORBIDDEN_KEYWORDS.search(cleaned)
    if match:
        return False, "", f"Forbidden SQL keyword detected: {match.group(1).upper()}."

    # Block system catalogs
    sys_match = _SYSTEM_TABLES.search(cleaned)
    if sys_match:
        return False, "", "Access to system tables is not permitted."

    # Validate referenced tables against allowlist
    cte_names = {
        m.group(1).lower()
        for m in re.finditer(r"(?:\bWITH|,)\s*([A-Za-z_][A-Za-z0-9_]*)\s+AS\s*\(", cleaned, re.IGNORECASE)
    }
    for tbl_match in _TABLE_REF_RE.finditer(cleaned):
        raw_name = tbl_match.group(1).strip('`"[]').lower()
        if raw_name in cte_names:
            continue
        if raw_name not in allowed_tables:
            return False, "", f"Table '{raw_name}' is not in the approved read-only schema."

    safe_max = max(1, min(int(max_rows), ABSOLUTE_MAX_ROWS))
    limit_match = _LIMIT_RE.search(cleaned)
    if limit_match:
        requested = int(limit_match.group(1))
        if requested > safe_max:
            cleaned = _LIMIT_RE.sub(f"LIMIT {safe_max}", cleaned, count=1)
    else:
        cleaned = f"{cleaned} LIMIT {safe_max}"

    return True, cleaned, ""


def execute_readonly_sql(
    sql: str,
    db_path: Path = DEFAULT_DB_PATH,
    max_rows: int = DEFAULT_MAX_ROWS,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """
    Validate and execute a single read-only SELECT query against SQLite (?mode=ro).
    """
    is_valid, safe_sql, err = validate_select_sql(sql, max_rows=max_rows)
    if not is_valid:
        return {"ok": False, "error": err, "sql": sql}

    if not db_path.exists():
        return {"ok": False, "error": f"Database file not found at {db_path}.", "sql": safe_sql}

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    deadline = time.monotonic() + float(timeout_sec)

    def _check_timeout() -> int:
        return 1 if time.monotonic() > deadline else 0

    try:
        with sqlite3.connect(uri, uri=True, timeout=timeout_sec) as conn:
            conn.row_factory = sqlite3.Row
            conn.set_progress_handler(_check_timeout, 1000)
            cur = conn.execute(safe_sql)
            columns = [desc[0] for desc in cur.description] if cur.description else []
            rows = [dict(r) for r in cur.fetchall()]
            return {
                "ok": True,
                "sql": safe_sql,
                "columns": columns,
                "row_count": len(rows),
                "rows": rows,
            }
    except sqlite3.OperationalError as exc:
        msg = str(exc)
        if "interrupted" in msg.lower():
            return {"ok": False, "error": "Query timed out.", "sql": safe_sql}
        return {"ok": False, "error": f"SQL execution error: {msg}", "sql": safe_sql}
    except sqlite3.Error as exc:
        return {"ok": False, "error": f"Database error: {type(exc).__name__}", "sql": safe_sql}
