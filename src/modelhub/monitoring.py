"""
src/modelhub/monitoring.py
--------------------------
Read-only Data Quality and Pipeline Health inspection utilities.
Connects to SQLite in read-only mode (when the file exists) and never
creates, modifies, or fabricates database tables or execution history.
"""

from pathlib import Path
import sqlite3
from typing import Any

DEFAULT_DB_PATH = Path("data/history.sqlite")
DEFAULT_QUARANTINE_DIR = Path("data/quarantine")


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    resolved = db_path.resolve()
    uri = f"file:{resolved.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def check_dataset_quality(
    ticker: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """
    Inspect stored OHLCV records in `daily_prices` for missing values,
    duplicate (ticker, trade_date) keys, and invalid price/volume values.
    """
    if not db_path.exists():
        return {
            "ok": True,
            "db_exists": False,
            "table_exists": False,
            "status": "no_data",
            "message": f"Database file not found at {db_path}.",
        }

    try:
        with _connect_readonly(db_path) as conn:
            if not _table_exists(conn, "daily_prices"):
                return {
                    "ok": True,
                    "db_exists": True,
                    "table_exists": False,
                    "status": "no_data",
                    "message": "Table 'daily_prices' does not exist in this database.",
                }

            params: tuple[Any, ...] = ()
            where_sql = ""
            if ticker:
                clean_ticker = str(ticker).strip().upper()
                where_sql = "WHERE ticker = ?"
                params = (clean_ticker,)

            total_rows = int(
                conn.execute(f"SELECT COUNT(*) FROM daily_prices {where_sql}", params).fetchone()[0]
            )
            if total_rows == 0:
                return {
                    "ok": True,
                    "db_exists": True,
                    "table_exists": True,
                    "ticker": ticker,
                    "total_records": 0,
                    "valid_records": 0,
                    "invalid_records": 0,
                    "duplicate_records": 0,
                    "missing_values": {},
                    "status": "no_data",
                }

            missing_values = {
                "open": int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM daily_prices {where_sql} {'AND' if where_sql else 'WHERE'} open IS NULL",
                        params,
                    ).fetchone()[0]
                ),
                "high": int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM daily_prices {where_sql} {'AND' if where_sql else 'WHERE'} high IS NULL",
                        params,
                    ).fetchone()[0]
                ),
                "low": int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM daily_prices {where_sql} {'AND' if where_sql else 'WHERE'} low IS NULL",
                        params,
                    ).fetchone()[0]
                ),
                "close": int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM daily_prices {where_sql} {'AND' if where_sql else 'WHERE'} close IS NULL",
                        params,
                    ).fetchone()[0]
                ),
                "volume": int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM daily_prices {where_sql} {'AND' if where_sql else 'WHERE'} volume IS NULL",
                        params,
                    ).fetchone()[0]
                ),
            }

            dup_row = conn.execute(
                f"""
                SELECT COALESCE(SUM(cnt - 1), 0)
                FROM (
                    SELECT COUNT(*) AS cnt
                    FROM daily_prices
                    {where_sql}
                    GROUP BY ticker, trade_date
                    HAVING COUNT(*) > 1
                )
                """,
                params,
            ).fetchone()
            duplicate_records = int(dup_row[0] or 0)

            invalid_records = int(
                conn.execute(
                    f"""
                    SELECT COUNT(*)
                    FROM daily_prices
                    {where_sql} {'AND' if where_sql else 'WHERE'} (
                        open IS NULL OR high IS NULL OR low IS NULL OR close IS NULL
                        OR open <= 0 OR high <= 0 OR low <= 0 OR close <= 0
                        OR volume < 0
                        OR high < low
                    )
                    """,
                    params,
                ).fetchone()[0]
            )

            valid_records = max(total_rows - invalid_records, 0)
            status = (
                "healthy"
                if (invalid_records == 0 and duplicate_records == 0)
                else "warning"
            )

            return {
                "ok": True,
                "db_exists": True,
                "table_exists": True,
                "ticker": str(ticker).strip().upper() if ticker else None,
                "total_records": total_rows,
                "valid_records": valid_records,
                "invalid_records": invalid_records,
                "duplicate_records": duplicate_records,
                "missing_values": missing_values,
                "status": status,
            }
    except sqlite3.Error as exc:
        return {"ok": False, "error": f"Database error while checking quality: {type(exc).__name__}"}


def get_pipeline_health_summary(
    limit: int = 20,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """
    Read recent ETL execution records from `pipeline_runs` without fabricating data.
    """
    safe_limit = max(1, min(int(limit), 100))
    if not db_path.exists():
        return {
            "ok": True,
            "db_exists": False,
            "table_exists": False,
            "status": "unknown",
            "message": f"Database file not found at {db_path}.",
            "recent_runs": [],
            "failed_runs": [],
        }

    try:
        with _connect_readonly(db_path) as conn:
            if not _table_exists(conn, "pipeline_runs"):
                return {
                    "ok": True,
                    "db_exists": True,
                    "table_exists": False,
                    "status": "not_configured",
                    "message": "Table 'pipeline_runs' does not exist in this database.",
                    "recent_runs": [],
                    "failed_runs": [],
                }

            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_runs,
                    COALESCE(SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END), 0) AS successful_runs,
                    COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0) AS failed_count,
                    COALESCE(SUM(rows_loaded), 0) AS total_rows_loaded,
                    COALESCE(SUM(rows_rejected), 0) AS total_rows_rejected
                FROM pipeline_runs
                """
            ).fetchone()

            recent_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT run_id, source, ticker, status, rows_fetched, rows_loaded,
                           rows_rejected, error_message, started_at, ended_at
                    FROM pipeline_runs
                    ORDER BY run_id DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()
            ]
            failed_rows = [r for r in recent_rows if r.get("status") == "failed"]

            total_runs = int(agg["total_runs"])
            failed_count = int(agg["failed_count"])
            overall_status = (
                "no_runs"
                if total_runs == 0
                else ("healthy" if failed_count == 0 else "degraded")
            )

            return {
                "ok": True,
                "db_exists": True,
                "table_exists": True,
                "status": overall_status,
                "total_runs": total_runs,
                "successful_runs": int(agg["successful_runs"]),
                "failed_count": failed_count,
                "total_rows_loaded": int(agg["total_rows_loaded"]),
                "total_rows_rejected": int(agg["total_rows_rejected"]),
                "recent_runs": recent_rows,
                "failed_runs": failed_rows,
            }
    except sqlite3.Error as exc:
        return {"ok": False, "error": f"Database error while checking pipeline health: {type(exc).__name__}"}


def get_quarantine_summary(
    quarantine_dir: Path = DEFAULT_QUARANTINE_DIR,
) -> dict[str, Any]:
    """Summarize quarantined CSV files without modifying or deleting them."""
    if not quarantine_dir.exists():
        return {
            "ok": True,
            "directory_exists": False,
            "file_count": 0,
            "total_quarantined_rows": 0,
            "files": [],
        }

    files: list[dict[str, Any]] = []
    total_rows = 0
    for path in sorted(quarantine_dir.glob("*.csv")):
        try:
            # Subtract 1 for header line
            line_count = max(sum(1 for _ in path.open("r", encoding="utf-8")) - 1, 0)
        except OSError:
            line_count = 0
        total_rows += line_count
        files.append({"filename": path.name, "row_count": line_count})

    return {
        "ok": True,
        "directory_exists": True,
        "file_count": len(files),
        "total_quarantined_rows": total_rows,
        "files": files,
    }
