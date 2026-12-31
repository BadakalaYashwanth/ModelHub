"""End-to-end integration tests for Rank 8: unified MCP Server, tools, resources, SQL & reports."""

import json
from pathlib import Path
import sqlite3

import pytest

from mcp_server.resources import register_resources
from mcp_server.tools.analytics_tools import register_analytics_tools
from mcp_server.tools.monitoring_tools import register_monitoring_tools
from mcp_server.tools.sql_tools import register_sql_tools
from src.modelhub.report_builder import build_report


class _FakeMCP:
    def __init__(self, name: str):
        self.name = name
        self.tools: dict = {}
        self.resources: dict = {}

    def tool(self):
        def decorator(fn):
            self.tools[fn.__name__] = fn
            return fn

        return decorator

    def resource(self, uri: str):
        def decorator(fn):
            self.resources[uri] = fn
            return fn

        return decorator


def _seed_integration_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE stocks (ticker TEXT PRIMARY KEY, market TEXT NOT NULL);
        INSERT INTO stocks VALUES ('TCS.NS', 'Indian');
        INSERT INTO stocks VALUES ('INFY.NS', 'Indian');

        CREATE TABLE daily_prices (
            ticker TEXT NOT NULL,
            trade_date TEXT NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume INTEGER NOT NULL,
            PRIMARY KEY (ticker, trade_date),
            FOREIGN KEY (ticker) REFERENCES stocks (ticker)
        );
        INSERT INTO daily_prices VALUES ('TCS.NS', '2025-01-01', 3800, 3850, 3790, 3820, 10000);
        INSERT INTO daily_prices VALUES ('TCS.NS', '2025-01-02', 3820, 3900, 3810, 3890, 12000);
        INSERT INTO daily_prices VALUES ('INFY.NS', '2025-01-01', 1800, 1830, 1790, 1810, 15000);
        INSERT INTO daily_prices VALUES ('INFY.NS', '2025-01-02', 1810, 1825, 1780, 1795, 14000);

        CREATE TABLE pipeline_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT,
            ticker TEXT,
            status TEXT,
            rows_fetched INTEGER,
            rows_loaded INTEGER,
            rows_rejected INTEGER,
            error_message TEXT,
            started_at TEXT,
            ended_at TEXT
        );
        INSERT INTO pipeline_runs (source, ticker, status, rows_fetched, rows_loaded, rows_rejected, error_message, started_at, ended_at)
        VALUES ('yfinance_api', 'TCS.NS', 'success', 2, 2, 0, NULL, '2025-01-02T00:00:00', '2025-01-02T00:00:05');
        """
    )
    conn.commit()
    conn.close()


def test_unified_registration_tools_and_resources(tmp_path: Path):
    db_file = tmp_path / "integration.sqlite"
    q_dir = tmp_path / "quarantine"
    _seed_integration_db(db_file)

    mcp = _FakeMCP("modelhub-readonly")
    register_analytics_tools(mcp)
    register_monitoring_tools(mcp, db_path=db_file, quarantine_dir=q_dir)
    register_sql_tools(mcp, db_path=db_file)
    register_resources(
        mcp,
        db_path=db_file,
        schema_sql_path=tmp_path / "no_schema.sql",
        queries_sql_path=tmp_path / "no_queries.sql",
    )

    assert set(mcp.tools.keys()) == {
        "compare_stocks_performance",
        "explain_stock_forecast",
        "compare_stock_forecasts",
        "inspect_database_data_quality",
        "get_pipeline_health_report",
        "inspect_quarantined_records",
        "run_readonly_sql_query",
    }
    assert set(mcp.resources.keys()) == {
        "modelhub://schema",
        "modelhub://stocks/indian",
        "modelhub://stocks/us",
        "modelhub://analytics-queries",
    }

    # Resource -> Schema matches real SQLite DB
    schema = json.loads(mcp.resources["modelhub://schema"]())
    assert [t["table"] for t in schema["tables"]] == ["daily_prices", "pipeline_runs", "stocks"]

    # Tool -> Data quality
    qa = mcp.tools["inspect_database_data_quality"]()
    assert qa["ok"] is True and qa["status"] == "healthy" and qa["total_records"] == 4

    # Tool -> Pipeline health
    ph = mcp.tools["get_pipeline_health_report"]()
    assert ph["ok"] is True and ph["status"] == "healthy" and ph["total_runs"] == 1

    # Tool -> Safe SQL + export to CSV & JSON
    sql_res = mcp.tools["run_readonly_sql_query"](
        "SELECT ticker, AVG(close) AS avg_close FROM daily_prices GROUP BY ticker ORDER BY ticker"
    )
    assert sql_res["ok"] is True and sql_res["row_count"] == 2
    csv_report = build_report("sql_result", sql_res["rows"], fmt="csv", label="avg_close")
    json_report = build_report("sql_result", sql_res["rows"], fmt="json", label="avg_close")
    assert csv_report["ok"] is True and json_report["ok"] is True

    # Tool -> Rejected SQL leaves DB untouched
    bad = mcp.tools["run_readonly_sql_query"]("DROP TABLE stocks")
    assert bad["ok"] is False
    still_there = mcp.tools["run_readonly_sql_query"]("SELECT COUNT(*) AS cnt FROM stocks")
    assert still_there["rows"][0]["cnt"] == 2

    # Tool -> Forecast explanation -> export
    exp = mcp.tools["explain_stock_forecast"]("TCS.NS", 3890.0, [3900.0, 3920.0, 3910.0], market="Indian")
    assert exp["ok"] is True and exp["overall_direction"] == "upward"
    exp_csv = build_report("forecast_explanation", exp, fmt="csv", label="TCS.NS")
    assert exp_csv["ok"] is True and exp_csv["row_count"] == 3


def test_real_fastmcp_unified_server_initializes():
    pytest.importorskip("mcp")
    from mcp_server.server import create_server

    server = create_server()
    assert server.name == "modelhub-readonly"
