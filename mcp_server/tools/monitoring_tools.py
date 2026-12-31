"""
mcp_server/tools/monitoring_tools.py
------------------------------------
Read-only MCP tools for Data Quality and Pipeline Health Q&A.
"""

import logging
from pathlib import Path
from typing import Any

from src.modelhub.monitoring import (
    DEFAULT_DB_PATH,
    DEFAULT_QUARANTINE_DIR,
    check_dataset_quality,
    get_pipeline_health_summary,
    get_quarantine_summary,
)

logger = logging.getLogger("modelhub.mcp.monitoring")


def register_monitoring_tools(
    mcp,
    db_path: Path = DEFAULT_DB_PATH,
    quarantine_dir: Path = DEFAULT_QUARANTINE_DIR,
) -> None:
    """Register Rank 4 read-only data quality and pipeline health tools."""

    @mcp.tool()
    def inspect_database_data_quality(ticker: str | None = None) -> dict[str, Any]:
        """Check stored OHLCV data in daily_prices for missing values, duplicates, and invalid rows."""
        try:
            return check_dataset_quality(ticker=ticker, db_path=db_path)
        except Exception:
            logger.exception("Failed to inspect database data quality")
            return {"ok": False, "error": "Unable to inspect database data quality."}

    @mcp.tool()
    def get_pipeline_health_report(limit: int = 20) -> dict[str, Any]:
        """Summarize ETL pipeline run history, success/failure counts, and recent errors (read-only)."""
        try:
            return get_pipeline_health_summary(limit=limit, db_path=db_path)
        except Exception:
            logger.exception("Failed to read pipeline health summary")
            return {"ok": False, "error": "Unable to retrieve pipeline health report."}

    @mcp.tool()
    def inspect_quarantined_records() -> dict[str, Any]:
        """Report count and filenames of quarantined CSV records rejected during ingestion."""
        try:
            return get_quarantine_summary(quarantine_dir=quarantine_dir)
        except Exception:
            logger.exception("Failed to inspect quarantine directory")
            return {"ok": False, "error": "Unable to inspect quarantined records."}
