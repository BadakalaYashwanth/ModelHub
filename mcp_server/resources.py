"""
mcp_server/resources.py
-----------------------
Read-only MCP Resources exposing verified ModelHub schema, supported stock
lists, and analytics SQL documentation (when present on disk).
"""

import json
import logging
from pathlib import Path
import sqlite3
from typing import Any

from stock_lists import indian_stocks, us_stocks

logger = logging.getLogger("modelhub.mcp.resources")

DEFAULT_DB_PATH = Path("data/history.sqlite")
DEFAULT_SCHEMA_SQL = Path("sql/schema.sql")
DEFAULT_QUERIES_SQL = Path("sql/analytics_queries.sql")


def _introspect_sqlite_schema(db_path: Path) -> dict[str, Any]:
    """Introspect actual SQLite tables, columns, PKs, and FKs in read-only mode."""
    if not db_path.exists():
        return {
            "source": "sqlite",
            "db_exists": False,
            "tables": [],
            "message": f"Database file not found at {db_path}.",
        }

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        table_rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        tables: list[dict[str, Any]] = []
        for (table_name,) in table_rows:
            cols = [
                {
                    "name": row[1],
                    "type": row[2],
                    "not_null": bool(row[3]),
                    "default": row[4],
                    "primary_key": bool(row[5]),
                }
                for row in conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
            ]
            fks = [
                {
                    "from_column": row[3],
                    "references_table": row[2],
                    "references_column": row[4],
                }
                for row in conn.execute(f'PRAGMA foreign_key_list("{table_name}")').fetchall()
            ]
            tables.append({"table": table_name, "columns": cols, "foreign_keys": fks})

    return {"source": "sqlite", "db_exists": True, "tables": tables}


def register_resources(
    mcp,
    db_path: Path = DEFAULT_DB_PATH,
    schema_sql_path: Path = DEFAULT_SCHEMA_SQL,
    queries_sql_path: Path = DEFAULT_QUERIES_SQL,
) -> None:
    """Register read-only MCP Resources on the FastMCP server."""

    @mcp.resource("modelhub://schema")
    def get_database_schema() -> str:
        """Return the actual database schema (from sql/schema.sql or read-only SQLite introspection)."""
        if schema_sql_path.exists():
            return json.dumps(
                {
                    "source": str(schema_sql_path),
                    "sql": schema_sql_path.read_text(encoding="utf-8"),
                },
                indent=2,
            )
        return json.dumps(_introspect_sqlite_schema(db_path), indent=2)

    @mcp.resource("modelhub://stocks/indian")
    def get_indian_stock_list() -> str:
        """Return supported Indian (NSE) stock ticker symbols."""
        return json.dumps(
            {
                "market": "Indian",
                "exchange": "NSE",
                "currency": "INR",
                "count": len(indian_stocks),
                "tickers": list(indian_stocks),
            },
            indent=2,
        )

    @mcp.resource("modelhub://stocks/us")
    def get_us_stock_list() -> str:
        """Return supported US stock ticker symbols."""
        return json.dumps(
            {
                "market": "US",
                "currency": "USD",
                "count": len(us_stocks),
                "tickers": list(us_stocks),
            },
            indent=2,
        )

    @mcp.resource("modelhub://analytics-queries")
    def get_analytics_queries() -> str:
        """Return verified read-only analytics SQL queries if sql/analytics_queries.sql exists."""
        if not queries_sql_path.exists():
            return json.dumps(
                {
                    "available": False,
                    "message": f"{queries_sql_path} not found in workspace.",
                },
                indent=2,
            )
        return json.dumps(
            {
                "available": True,
                "source": str(queries_sql_path),
                "sql": queries_sql_path.read_text(encoding="utf-8"),
            },
            indent=2,
        )
