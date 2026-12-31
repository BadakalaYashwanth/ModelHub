"""Unit & real-SQLite tests for Rank 6: MCP Resources Integration."""

import json
from pathlib import Path
import sqlite3

from mcp_server.resources import register_resources


class _FakeMCP:
    def __init__(self, name: str):
        self.name = name
        self.resources: dict = {}

    def resource(self, uri: str):
        def decorator(fn):
            self.resources[uri] = fn
            return fn

        return decorator


def test_register_and_read_stock_list_resources(tmp_path: Path):
    mcp = _FakeMCP("modelhub-readonly")
    register_resources(
        mcp,
        db_path=tmp_path / "none.sqlite",
        schema_sql_path=tmp_path / "missing_schema.sql",
        queries_sql_path=tmp_path / "missing_queries.sql",
    )

    assert set(mcp.resources.keys()) == {
        "modelhub://schema",
        "modelhub://stocks/indian",
        "modelhub://stocks/us",
        "modelhub://analytics-queries",
    }

    in_payload = json.loads(mcp.resources["modelhub://stocks/indian"]())
    assert in_payload["market"] == "Indian"
    assert in_payload["count"] > 0

    us_payload = json.loads(mcp.resources["modelhub://stocks/us"]())
    assert us_payload["market"] == "US"
    assert us_payload["count"] > 0


def test_schema_resource_introspects_real_sqlite(tmp_path: Path):
    db_file = tmp_path / "real.sqlite"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE stocks (ticker TEXT PRIMARY KEY, market TEXT NOT NULL)")
    conn.execute(
        "CREATE TABLE daily_prices ("
        "ticker TEXT, trade_date TEXT, close REAL, "
        "PRIMARY KEY (ticker, trade_date), "
        "FOREIGN KEY (ticker) REFERENCES stocks (ticker))"
    )
    conn.commit()
    conn.close()

    mcp = _FakeMCP("modelhub-readonly")
    register_resources(
        mcp,
        db_path=db_file,
        schema_sql_path=tmp_path / "missing_schema.sql",
        queries_sql_path=tmp_path / "missing_queries.sql",
    )

    schema = json.loads(mcp.resources["modelhub://schema"]())
    assert schema["source"] == "sqlite"
    assert schema["db_exists"] is True
    names = [t["table"] for t in schema["tables"]]
    assert names == ["daily_prices", "stocks"]
    assert len(schema["tables"][0]["foreign_keys"]) == 1


def test_analytics_queries_resource_handles_missing_and_present_file(tmp_path: Path):
    mcp = _FakeMCP("modelhub-readonly")
    q_file = tmp_path / "analytics_queries.sql"
    register_resources(
        mcp,
        db_path=tmp_path / "none.sqlite",
        schema_sql_path=tmp_path / "missing.sql",
        queries_sql_path=q_file,
    )

    missing = json.loads(mcp.resources["modelhub://analytics-queries"]())
    assert missing["available"] is False

    q_file.write_text("SELECT ticker, close FROM daily_prices LIMIT 10;", encoding="utf-8")
    present = json.loads(mcp.resources["modelhub://analytics-queries"]())
    assert present["available"] is True
    assert "SELECT ticker" in present["sql"]
