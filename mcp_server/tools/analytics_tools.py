"""
mcp_server/tools/analytics_tools.py
-----------------------------------
Read-only MCP tools for stock comparison and LSTM forecast explanation.
Reuses src.modelhub.analytics without modifying stored data or the LSTM model.
"""

import logging
from typing import Any

from src.modelhub.analytics import (
    compare_forecasts,
    compare_stocks,
    explain_forecast,
)

logger = logging.getLogger("modelhub.mcp.analytics")


def register_analytics_tools(mcp) -> None:
    """Register Rank 3 comparison and forecast explanation tools on FastMCP."""

    @mcp.tool()
    def compare_stocks_performance(
        tickers: list[str],
        market: str = "Indian",
        period: str = "6mo",
    ) -> dict[str, Any]:
        """Compare two or more stocks over an equivalent overlapping historical period."""
        try:
            return compare_stocks(tickers=tickers, market=market, period=period)
        except Exception:
            logger.exception("Failed to compare stocks")
            return {"ok": False, "error": "Unable to compare the requested stocks."}

    @mcp.tool()
    def explain_stock_forecast(
        ticker: str,
        current_price: float,
        predictions: list[float],
        market: str = "Indian",
    ) -> dict[str, Any]:
        """Explain an LSTM forecast sequence with daily changes, percentages, direction, and high/low days."""
        try:
            return explain_forecast(
                ticker=ticker,
                current_price=current_price,
                predictions=predictions,
                market=market,
            )
        except Exception:
            logger.exception("Failed to explain forecast")
            return {"ok": False, "error": "Unable to explain the forecast."}

    @mcp.tool()
    def compare_stock_forecasts(items: list[dict[str, Any]]) -> dict[str, Any]:
        """Compare LSTM forecast movements across two or more stocks."""
        try:
            return compare_forecasts(items=items)
        except Exception:
            logger.exception("Failed to compare forecasts")
            return {"ok": False, "error": "Unable to compare stock forecasts."}
