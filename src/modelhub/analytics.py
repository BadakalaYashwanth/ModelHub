"""
src/modelhub/analytics.py
-------------------------
Read-only stock comparison and LSTM forecast explanation analytics.
Uses actual OHLCV DataFrames and existing model outputs without modifying
stored data or retraining the LSTM model.
"""

from typing import Any, Callable

import numpy as np
import pandas as pd

from utils.data_fetcher import fetch_indian_stock, fetch_us_stock


def _currency_symbol(market: str) -> str:
    return "$" if str(market).strip().upper() == "US" else "₹"


def compare_stocks(
    tickers: list[str],
    market: str = "Indian",
    period: str = "6mo",
    fetch_fn: Callable[[str, str], pd.DataFrame | None] | None = None,
) -> dict[str, Any]:
    """
    Compare two or more stocks over an equivalent overlapping time period.

    Returns a JSON-serializable dict with per-stock metrics, missing tickers,
    overlapping date range, and summary highlights.
    """
    cleaned_tickers = [str(t).strip().upper() for t in tickers if str(t).strip()]
    if len(cleaned_tickers) < 2:
        return {"ok": False, "error": "Provide at least two valid ticker symbols to compare."}

    if fetch_fn is None:
        fetch_fn = fetch_us_stock if str(market).strip().upper() == "US" else fetch_indian_stock

    series_map: dict[str, pd.DataFrame] = {}
    missing_tickers: list[str] = []

    for tk in cleaned_tickers:
        df = fetch_fn(tk, period)
        if df is None or df.empty or "Close" not in df.columns:
            missing_tickers.append(tk)
            continue
        work = df.copy()
        work.index = pd.to_datetime(work.index).normalize()
        work = work.sort_index()
        series_map[tk] = work

    if not series_map:
        return {
            "ok": False,
            "error": "No historical data available for the requested tickers.",
            "missing_tickers": missing_tickers,
        }

    # Align to equivalent overlapping date range where possible
    common_start = max(df.index.min() for df in series_map.values())
    common_end = min(df.index.max() for df in series_map.values())
    has_overlap = common_start < common_end

    currency = _currency_symbol(market)
    rows: list[dict[str, Any]] = []

    for tk, df in series_map.items():
        window = df.loc[common_start:common_end] if has_overlap else df
        if window.empty or len(window) < 2:
            missing_tickers.append(tk)
            continue

        close = window["Close"].astype(float)
        start_price = float(close.iloc[0])
        current_price = float(close.iloc[-1])
        abs_change = current_price - start_price
        period_return_pct = 0.0 if start_price == 0 else (abs_change / start_price) * 100.0
        daily_returns = close.pct_change().dropna()
        volatility_pct = float(daily_returns.std() * 100.0) if len(daily_returns) > 1 else 0.0
        avg_volume = float(window["Volume"].mean()) if "Volume" in window.columns else 0.0

        rows.append(
            {
                "ticker": tk,
                "currency": currency,
                "trading_days": int(len(window)),
                "start_date": str(window.index[0])[:10],
                "end_date": str(window.index[-1])[:10],
                "start_price": round(start_price, 2),
                "current_price": round(current_price, 2),
                "abs_change": round(abs_change, 2),
                "period_return_pct": round(period_return_pct, 2),
                "period_high": round(float(close.max()), 2),
                "period_low": round(float(close.min()), 2),
                "avg_close": round(float(close.mean()), 2),
                "volatility_pct": round(volatility_pct, 2),
                "avg_volume": int(round(avg_volume)),
            }
        )

    if not rows:
        return {
            "ok": False,
            "error": "Insufficient overlapping historical data to compare the requested tickers.",
            "missing_tickers": missing_tickers,
        }

    best = max(rows, key=lambda r: r["period_return_pct"])
    worst = min(rows, key=lambda r: r["period_return_pct"])
    most_volatile = max(rows, key=lambda r: r["volatility_pct"])

    return {
        "ok": True,
        "market": market,
        "period": period,
        "currency": currency,
        "aligned_overlap": has_overlap,
        "common_start_date": str(common_start)[:10] if has_overlap else None,
        "common_end_date": str(common_end)[:10] if has_overlap else None,
        "comparisons": rows,
        "missing_tickers": missing_tickers,
        "highlights": {
            "best_performer": best["ticker"],
            "best_return_pct": best["period_return_pct"],
            "worst_performer": worst["ticker"],
            "worst_return_pct": worst["period_return_pct"],
            "highest_volatility": most_volatile["ticker"],
            "highest_volatility_pct": most_volatile["volatility_pct"],
        },
        "data_type": "historical_market_data",
    }


def explain_forecast(
    ticker: str,
    current_price: float,
    predictions: list[float],
    market: str = "Indian",
) -> dict[str, Any]:
    """
    Generate a structured, quantitative explanation of an LSTM forecast sequence.
    """
    clean_ticker = str(ticker).strip().upper()
    if not clean_ticker:
        return {"ok": False, "error": "Ticker symbol is required."}
    if not predictions:
        return {"ok": False, "error": "Prediction list cannot be empty."}

    cur = float(current_price)
    if cur <= 0:
        return {"ok": False, "error": "Current price must be greater than zero."}

    currency = _currency_symbol(market)
    preds = [float(p) for p in predictions]
    daily_breakdown: list[dict[str, Any]] = []

    for i, pred in enumerate(preds, start=1):
        prev = cur if i == 1 else preds[i - 2]
        diff_prev = pred - prev
        pct_prev = 0.0 if prev == 0 else (diff_prev / prev) * 100.0
        diff_cur = pred - cur
        pct_cur = (diff_cur / cur) * 100.0
        direction = "up" if diff_prev > 0 else ("down" if diff_prev < 0 else "flat")

        daily_breakdown.append(
            {
                "day": f"Day {i}",
                "day_number": i,
                "forecast_price": round(pred, 2),
                "change_from_prev": round(diff_prev, 2),
                "change_pct_from_prev": round(pct_prev, 2),
                "change_from_current": round(diff_cur, 2),
                "change_pct_from_current": round(pct_cur, 2),
                "direction": direction,
            }
        )

    final_price = preds[-1]
    net_change = final_price - cur
    net_change_pct = (net_change / cur) * 100.0
    if net_change > 0:
        overall_direction = "upward"
    elif net_change < 0:
        overall_direction = "downward"
    else:
        overall_direction = "flat"

    highest_row = max(daily_breakdown, key=lambda r: r["forecast_price"])
    lowest_row = min(daily_breakdown, key=lambda r: r["forecast_price"])

    summary = (
        f"For {clean_ticker}, the {len(preds)}-day model estimate moves from "
        f"{currency}{cur:,.2f} to {currency}{final_price:,.2f} "
        f"({net_change:+,.2f}, {net_change_pct:+.2f}% — {overall_direction}). "
        f"Highest estimate: {highest_row['day']} at {currency}{highest_row['forecast_price']:,.2f}; "
        f"Lowest estimate: {lowest_row['day']} at {currency}{lowest_row['forecast_price']:,.2f}."
    )

    return {
        "ok": True,
        "ticker": clean_ticker,
        "market": market,
        "currency": currency,
        "horizon_days": len(preds),
        "current_price": round(cur, 2),
        "final_forecast_price": round(final_price, 2),
        "net_change": round(net_change, 2),
        "net_change_pct": round(net_change_pct, 2),
        "overall_direction": overall_direction,
        "highest_day": highest_row["day"],
        "highest_price": highest_row["forecast_price"],
        "lowest_day": lowest_row["day"],
        "lowest_price": lowest_row["forecast_price"],
        "daily_breakdown": daily_breakdown,
        "summary": summary,
        "data_type": "model_generated_estimate",
        "disclaimer": (
            "These values are model-generated LSTM estimates for educational purposes only, "
            "not guaranteed future prices or financial advice."
        ),
    }


def compare_forecasts(items: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compare LSTM forecast summaries across two or more stocks.
    Each item requires: ticker, current_price, predictions, optional market.
    """
    if len(items) < 2:
        return {"ok": False, "error": "Provide at least two stock forecasts to compare."}

    explanations: list[dict[str, Any]] = []
    errors: list[str] = []

    for item in items:
        res = explain_forecast(
            ticker=item.get("ticker", ""),
            current_price=float(item.get("current_price", 0)),
            predictions=list(item.get("predictions", [])),
            market=item.get("market", "Indian"),
        )
        if res.get("ok"):
            explanations.append(res)
        else:
            errors.append(f"{item.get('ticker', 'UNKNOWN')}: {res.get('error')}")

    if len(explanations) < 2:
        return {
            "ok": False,
            "error": "Need at least two valid forecasts to compare.",
            "details": errors,
        }

    ranked = sorted(explanations, key=lambda r: r["net_change_pct"], reverse=True)
    comparison_rows = [
        {
            "ticker": r["ticker"],
            "market": r["market"],
            "currency": r["currency"],
            "horizon_days": r["horizon_days"],
            "current_price": r["current_price"],
            "final_forecast_price": r["final_forecast_price"],
            "net_change": r["net_change"],
            "net_change_pct": r["net_change_pct"],
            "overall_direction": r["overall_direction"],
            "highest_price": r["highest_price"],
            "lowest_price": r["lowest_price"],
        }
        for r in ranked
    ]

    return {
        "ok": True,
        "count": len(comparison_rows),
        "forecasts": comparison_rows,
        "highest_expected_return_ticker": ranked[0]["ticker"],
        "highest_expected_return_pct": ranked[0]["net_change_pct"],
        "errors": errors,
        "data_type": "model_generated_estimate",
        "disclaimer": (
            "Forecasts are model-generated estimates for educational purposes only, "
            "not guaranteed future prices or financial advice."
        ),
    }
