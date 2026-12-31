"""
mcp_server/server.py
--------------------
Unified read-only Stock Market MCP Server (FastMCP, stdio transport).

Wires together all currently implemented Rank 3–7 modules:
  - Rank 3: Stock Comparison & Forecast Explanation tools
  - Rank 4: Data Quality & Pipeline Health tools
  - Rank 6: Read-only MCP Resources (schema, stock lists, analytics SQL)
  - Rank 7: Validated Read-only NL-to-SQL execution tool

Run standalone:
    python -m mcp_server.server
"""

import logging
from pathlib import Path
import sys

from mcp.server.fastmcp import FastMCP

from mcp_server.resources import register_resources
from mcp_server.tools.analytics_tools import register_analytics_tools
from mcp_server.tools.monitoring_tools import register_monitoring_tools
from mcp_server.tools.sql_tools import register_sql_tools

DEFAULT_DB_PATH = Path("data/history.sqlite")
DEFAULT_QUARANTINE_DIR = Path("data/quarantine")


def _configure_stderr_logging() -> None:
    """Route logs to stderr so stdout stays strictly reserved for MCP stdio frames."""
    root = logging.getLogger()
    if not any(
        isinstance(h, logging.StreamHandler) and h.stream is sys.stderr
        for h in root.handlers
    ):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        root.handlers.clear()
        root.addHandler(handler)
    root.setLevel(logging.INFO)


def create_server(
    db_path: Path = DEFAULT_DB_PATH,
    quarantine_dir: Path = DEFAULT_QUARANTINE_DIR,
) -> FastMCP:
    """Create and configure the unified read-only ModelHub FastMCP server."""
    _configure_stderr_logging()
    mcp = FastMCP("modelhub-readonly")

    # Tools (Ranks 3, 4, 7)
    register_analytics_tools(mcp)
    register_monitoring_tools(mcp, db_path=db_path, quarantine_dir=quarantine_dir)
    register_sql_tools(mcp, db_path=db_path)

    # Resources (Rank 6)
    register_resources(mcp, db_path=db_path)

    return mcp


def main() -> None:
    """Launch the MCP server over stdio transport."""
    server = create_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
