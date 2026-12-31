"""
mcp_server/tools/sql_tools.py
-----------------------------
Read-only MCP tool for validated Natural Language -> SQL execution (Rank 7).
"""

import logging
from pathlib import Path
from typing import Any

from src.modelhub.sql_guard import (
    DEFAULT_DB_PATH,
    DEFAULT_MAX_ROWS,
    execute_readonly_sql,
)

logger = logging.getLogger("modelhub.mcp.sql")


def register_sql_tools(mcp, db_path: Path = DEFAULT_DB_PATH) -> None:
    """Register the secure read-only SQL execution tool on FastMCP."""

    @mcp.tool()
    def run_readonly_sql_query(sql: str, max_rows: int = DEFAULT_MAX_ROWS) -> dict[str, Any]:
        """Execute a validated read-only SELECT query against approved ModelHub tables."""
        try:
            return execute_readonly_sql(sql=sql, db_path=db_path, max_rows=max_rows)
        except Exception:
            logger.exception("Read-only SQL tool failed")
            return {"ok": False, "error": "Unable to execute SQL query."}
