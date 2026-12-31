"""Unit tests for Rank 5: natural-language CSV/JSON report generation."""

import csv
import io
import json
from unittest.mock import MagicMock

from src.modelhub.agent import run_agent_turn
from src.modelhub.analytics import compare_stocks, explain_forecast
from src.modelhub.report_builder import build_report


def test_build_csv_report_from_forecast_explanation():
    forecast = explain_forecast("TCS.NS", 100.0, [102.0, 105.0, 103.0], market="Indian")
    report = build_report("forecast_explanation", forecast, fmt="csv", label="TCS.NS")

    assert report["ok"] is True
    assert report["filename"].endswith(".csv")
    assert report["mime"] == "text/csv"
    assert report["row_count"] == 3

    parsed = list(csv.DictReader(io.StringIO(report["content_bytes"].decode("utf-8"))))
    assert len(parsed) == 3
    assert parsed[0]["day"] == "Day 1"
    assert float(parsed[0]["forecast_price"]) == 102.0


def test_build_json_report_from_stock_comparison():
    import pandas as pd

    def fake_fetch(ticker, period):
        prices = [100.0, 110.0] if ticker == "TCS.NS" else [200.0, 190.0]
        return pd.DataFrame(
            {"Open": prices, "High": prices, "Low": prices, "Close": prices, "Volume": [1000, 1000]},
            index=pd.date_range("2025-01-01", periods=2, freq="D"),
        )

    comp = compare_stocks(["TCS.NS", "INFY.NS"], market="Indian", fetch_fn=fake_fetch)
    report = build_report("stock_comparison", comp, fmt="json", label="tcs_infy")

    assert report["ok"] is True
    assert report["filename"].endswith(".json")
    assert report["mime"] == "application/json"

    parsed = json.loads(report["content_bytes"].decode("utf-8"))
    assert parsed["ok"] is True
    assert parsed["data_type"] == "historical_market_data"
    assert len(parsed["comparisons"]) == 2


def test_build_report_rejects_empty_failed_and_bad_format():
    assert build_report("generic", [], fmt="csv")["ok"] is False
    assert build_report("generic", {"ok": False, "error": "boom"}, fmt="json")["ok"] is False
    assert build_report("generic", [{"a": 1}], fmt="xlsx")["ok"] is False


def test_agent_handles_report_export_request_via_mcp(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    tools = [
        {
            "name": "inspect_database_data_quality",
            "description": "Inspect DB data quality.",
            "inputSchema": {"type": "object", "properties": {"ticker": {"type": "string"}}},
        }
    ]
    fc_resp = MagicMock()
    fc_resp.status_code = 200
    fc_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [{"functionCall": {"name": "inspect_database_data_quality", "args": {}}}]
                }
            }
        ]
    }
    final_resp = MagicMock()
    final_resp.status_code = 200
    final_resp.json.return_value = {
        "candidates": [
            {"content": {"parts": [{"text": "Data quality summary retrieved and ready to export."}]}}
        ]
    }
    mock_tool = MagicMock(return_value={"ok": True, "status": "healthy", "total_records": 10})

    res = run_agent_turn(
        user_message="Export the data quality summary as CSV",
        history=[],
        tool_discover_fn=lambda: tools,
        tool_call_fn=mock_tool,
        post_fn=MagicMock(side_effect=[fc_resp, final_resp]),
    )
    assert res["ok"] is True
    assert res["tools_used"][0]["name"] == "inspect_database_data_quality"
