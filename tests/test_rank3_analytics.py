"""Unit & integration tests for Rank 3: stock comparison and forecast explanation."""

from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from mcp_server.tools.analytics_tools import register_analytics_tools
from src.modelhub.agent import run_agent_turn
from src.modelhub.analytics import (
    compare_forecasts,
    compare_stocks,
    explain_forecast,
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


def _make_df(start: str, prices: list[float], volume: int = 10000) -> pd.DataFrame:
    dates = pd.date_range(start, periods=len(prices), freq="D")
    arr = np.array(prices, dtype=float)
    return pd.DataFrame(
        {
            "Open": arr - 1.0,
            "High": arr + 2.0,
            "Low": arr - 2.0,
            "Close": arr,
            "Volume": np.full(len(prices), volume),
        },
        index=dates,
    )


def test_compare_stocks_two_and_multiple_overlapping():
    data = {
        "TCS.NS": _make_df("2025-01-01", [100, 102, 105, 110, 112]),
        "INFY.NS": _make_df("2025-01-02", [200, 198, 196, 195, 190]),
        "RELIANCE.NS": _make_df("2025-01-01", [300, 303, 306, 309, 315]),
    }

    res = compare_stocks(
        tickers=["TCS.NS", "INFY.NS", "RELIANCE.NS"],
        market="Indian",
        period="6mo",
        fetch_fn=lambda tk, period: data.get(tk),
    )

    assert res["ok"] is True
    assert res["aligned_overlap"] is True
    assert res["common_start_date"] == "2025-01-02"
    assert res["common_end_date"] == "2025-01-05"
    assert len(res["comparisons"]) == 3
    assert res["missing_tickers"] == []
    assert res["highlights"]["best_performer"] == "TCS.NS"
    assert res["currency"] == "₹"
    assert res["data_type"] == "historical_market_data"


def test_compare_stocks_handles_missing_ticker():
    data = {"TCS.NS": _make_df("2025-01-01", [100, 105, 110])}
    res = compare_stocks(
        tickers=["TCS.NS", "UNKNOWN.NS"],
        market="Indian",
        fetch_fn=lambda tk, period: data.get(tk),
    )
    assert res["ok"] is True
    assert res["missing_tickers"] == ["UNKNOWN.NS"]
    assert len(res["comparisons"]) == 1


def test_explain_forecast_calculations_and_high_low():
    preds = [105.0, 102.0, 108.0, 106.0, 110.0, 109.0, 112.0]
    res = explain_forecast("TCS.NS", current_price=100.0, predictions=preds, market="Indian")

    assert res["ok"] is True
    assert res["horizon_days"] == 7
    assert res["overall_direction"] == "upward"
    assert res["net_change"] == 12.0
    assert res["net_change_pct"] == 12.0
    assert res["highest_day"] == "Day 7"
    assert res["highest_price"] == 112.0
    assert res["lowest_day"] == "Day 2"
    assert res["lowest_price"] == 102.0
    assert res["data_type"] == "model_generated_estimate"
    assert res["daily_breakdown"][0]["change_from_prev"] == 5.0
    assert res["daily_breakdown"][0]["change_pct_from_prev"] == 5.0
    assert res["daily_breakdown"][1]["change_from_prev"] == -3.0


def test_compare_forecasts_ranks_by_expected_return():
    res = compare_forecasts(
        [
            {"ticker": "TCS.NS", "current_price": 100.0, "predictions": [101.0, 102.0], "market": "Indian"},
            {"ticker": "INFY.NS", "current_price": 100.0, "predictions": [104.0, 108.0], "market": "Indian"},
        ]
    )
    assert res["ok"] is True
    assert res["highest_expected_return_ticker"] == "INFY.NS"
    assert res["highest_expected_return_pct"] == 8.0


def test_register_analytics_tools_read_only():
    mcp = _FakeMCP("modelhub-readonly")
    register_analytics_tools(mcp)
    assert set(mcp.tools.keys()) == {
        "compare_stocks_performance",
        "explain_stock_forecast",
        "compare_stock_forecasts",
    }


def test_agent_selects_forecast_explanation_tool(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    tools = [
        {
            "name": "explain_stock_forecast",
            "description": "Explain an LSTM forecast sequence.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "current_price": {"type": "number"},
                    "predictions": {"type": "array", "items": {"type": "number"}},
                },
            },
        }
    ]

    fc_resp = MagicMock()
    fc_resp.status_code = 200
    fc_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "explain_stock_forecast",
                                "args": {
                                    "ticker": "TCS.NS",
                                    "current_price": 100.0,
                                    "predictions": [102.0, 104.0],
                                },
                            }
                        }
                    ]
                }
            }
        ]
    }
    final_resp = MagicMock()
    final_resp.status_code = 200
    final_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "TCS.NS estimate rises from ₹100.00 to ₹104.00 (+4.00%)."}]
                }
            }
        ]
    }

    mock_tool_call = MagicMock(
        return_value=explain_forecast("TCS.NS", 100.0, [102.0, 104.0], market="Indian")
    )

    res = run_agent_turn(
        user_message="Explain the forecast for TCS.NS",
        history=[],
        tool_discover_fn=lambda: tools,
        tool_call_fn=mock_tool_call,
        post_fn=MagicMock(side_effect=[fc_resp, final_resp]),
    )
    assert res["ok"] is True
    assert res["tools_used"][0]["name"] == "explain_stock_forecast"
    mock_tool_call.assert_called_once()
