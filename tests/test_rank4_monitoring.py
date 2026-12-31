"""Unit & real-SQLite integration tests for Rank 4: Data Quality & Pipeline Health."""

from pathlib import Path
import sqlite3
from unittest.mock import MagicMock

from mcp_server.tools.monitoring_tools import register_monitoring_tools
from src.modelhub.agent import run_agent_turn
from src.modelhub.monitoring import (
    check_dataset_quality,
    get_pipeline_health_summary,
    get_quarantine_summary,
)


class _FakeMCP:
    def __init__(self, name: str):
        self.name = name
        self.tools: dict = {}

    def tool(self):
        def decorator(fn):
            self.tools[fn.__name__] = fn
            return fn

        return decorator


def _seed_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE daily_prices (
            ticker TEXT,
            trade_date TEXT,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER
        );
        INSERT INTO daily_prices VALUES ('TCS.NS', '2025-01-01', 100, 105, 99, 104, 1000);
        INSERT INTO daily_prices VALUES ('TCS.NS', '2025-01-01', 100, 105, 99, 104, 1000);
        INSERT INTO daily_prices VALUES ('TCS.NS', '2025-01-02', -10, 102, 105, NULL, -5);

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
        VALUES ('yfinance_api', 'TCS.NS', 'success', 100, 10, 0, NULL, '2025-01-01T00:00:00', '2025-01-01T00:01:00');
        INSERT INTO pipeline_runs (source, ticker, status, rows_fetched, rows_loaded, rows_rejected, error_message, started_at, ended_at)
        VALUES ('yfinance_api', 'INFY.NS', 'failed', 0, 0, 0, 'timeout', '2025-01-02T00:00:00', '2025-01-02T00:00:30');
        """
    )
    conn.commit()
    conn.close()


def test_check_dataset_quality_real_sqlite(tmp_path: Path):
    db_file = tmp_path / "test.sqlite"
    _seed_db(db_file)

    res = check_dataset_quality(ticker="TCS.NS", db_path=db_file)
    assert res["ok"] is True
    assert res["total_records"] == 3
    assert res["duplicate_records"] == 1
    assert res["invalid_records"] == 1
    assert res["valid_records"] == 2
    assert res["missing_values"]["close"] == 1
    assert res["status"] == "warning"


def test_check_dataset_quality_missing_db_and_table(tmp_path: Path):
    missing_res = check_dataset_quality(db_path=tmp_path / "nope.sqlite")
    assert missing_res["ok"] is True
    assert missing_res["status"] == "no_data"

    empty_db = tmp_path / "empty.sqlite"
    sqlite3.connect(empty_db).close()
    no_table = check_dataset_quality(db_path=empty_db)
    assert no_table["table_exists"] is False
    assert no_table["status"] == "no_data"


def test_get_pipeline_health_summary_real_sqlite(tmp_path: Path):
    db_file = tmp_path / "test.sqlite"
    _seed_db(db_file)

    res = get_pipeline_health_summary(limit=10, db_path=db_file)
    assert res["ok"] is True
    assert res["status"] == "degraded"
    assert res["total_runs"] == 2
    assert res["successful_runs"] == 1
    assert res["failed_count"] == 1
    assert res["failed_runs"][0]["ticker"] == "INFY.NS"


def test_get_quarantine_summary(tmp_path: Path):
    q_dir = tmp_path / "quarantine"
    q_dir.mkdir()
    (q_dir / "TCS_NS_20250101.csv").write_text("trade_date,Close\n2025-01-01,-5\n2025-01-02,\n", encoding="utf-8")

    res = get_quarantine_summary(quarantine_dir=q_dir)
    assert res["ok"] is True
    assert res["file_count"] == 1
    assert res["total_quarantined_rows"] == 2


def test_register_monitoring_tools_read_only(tmp_path: Path):
    mcp = _FakeMCP("modelhub-readonly")
    register_monitoring_tools(mcp, db_path=tmp_path / "x.sqlite", quarantine_dir=tmp_path / "q")
    assert set(mcp.tools.keys()) == {
        "inspect_database_data_quality",
        "get_pipeline_health_report",
        "inspect_quarantined_records",
    }


def test_agent_selects_pipeline_health_tool(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    tools = [
        {
            "name": "get_pipeline_health_report",
            "description": "Summarize ETL pipeline health.",
            "inputSchema": {"type": "object", "properties": {"limit": {"type": "integer"}}},
        }
    ]
    fc_resp = MagicMock()
    fc_resp.status_code = 200
    fc_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [{"functionCall": {"name": "get_pipeline_health_report", "args": {"limit": 10}}}]
                }
            }
        ]
    }
    final_resp = MagicMock()
    final_resp.status_code = 200
    final_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "Pipeline status is degraded with 1 failed run."}]}}]
    }
    mock_tool_call = MagicMock(return_value={"ok": True, "status": "degraded", "failed_count": 1})

    res = run_agent_turn(
        user_message="What is the current pipeline status?",
        history=[],
        tool_discover_fn=lambda: tools,
        tool_call_fn=mock_tool_call,
        post_fn=MagicMock(side_effect=[fc_resp, final_resp]),
    )
    assert res["ok"] is True
    assert res["tools_used"][0]["name"] == "get_pipeline_health_report"
    mock_tool_call.assert_called_once()
