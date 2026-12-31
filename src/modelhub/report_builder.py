"""
src/modelhub/report_builder.py
------------------------------
Convert actual MCP tool payloads into validated CSV or JSON downloadable bytes.
Never fabricates records or reports success on empty/invalid inputs.
"""

from datetime import datetime, timezone
import json
import re
from typing import Any

import pandas as pd


def _safe_slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value or "").strip())
    return cleaned.strip("_").lower() or "report"


def _extract_rows(report_type: str, payload: Any) -> list[dict[str, Any]]:
    """Extract tabular rows from known ModelHub MCP tool payloads."""
    if payload is None:
        return []
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if not isinstance(payload, dict):
        return []

    if report_type == "stock_comparison":
        return list(payload.get("comparisons") or [])
    if report_type == "forecast_explanation":
        return list(payload.get("daily_breakdown") or [])
    if report_type == "pipeline_health":
        return list(payload.get("recent_runs") or [])
    if "prices" in payload and isinstance(payload["prices"], list):
        return payload["prices"]
    if "predictions" in payload and isinstance(payload["predictions"], list):
        return payload["predictions"]
    if "records" in payload and isinstance(payload["records"], list):
        return payload["records"]
    if "summary" in payload and isinstance(payload["summary"], list):
        return payload["summary"]
    return [payload]


def build_report(
    report_type: str,
    payload: Any,
    fmt: str = "csv",
    label: str | None = None,
) -> dict[str, Any]:
    """
    Build a downloadable CSV or JSON report from an actual MCP tool payload.

    Returns:
        {
            "ok": bool,
            "filename": str,
            "mime": str,
            "content_bytes": bytes,
            "row_count": int,
            "format": str,
            "report_type": str,
            "error": str (only when ok is False),
        }
    """
    clean_fmt = str(fmt or "").strip().lower()
    if clean_fmt not in ("csv", "json"):
        return {
            "ok": False,
            "error": f"Unsupported report format '{fmt}'. Choose 'csv' or 'json'.",
        }

    if isinstance(payload, dict) and payload.get("ok") is False:
        return {
            "ok": False,
            "error": payload.get("error", "Cannot export report from a failed tool result."),
        }

    rows = _extract_rows(report_type, payload)
    if not rows:
        return {
            "ok": False,
            "error": "No data available to export for this report request.",
        }

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    type_slug = _safe_slug(report_type)
    label_slug = f"_{_safe_slug(label)}" if label else ""
    filename = f"modelhub_{type_slug}{label_slug}_{ts}.{clean_fmt}"

    try:
        if clean_fmt == "csv":
            df = pd.DataFrame(rows)
            content_bytes = df.to_csv(index=False).encode("utf-8")
            mime = "text/csv"
        else:
            export_obj = (
                payload
                if isinstance(payload, dict)
                else {"report_type": report_type, "generated_at_utc": ts, "records": rows}
            )
            content_bytes = json.dumps(export_obj, indent=2, default=str).encode("utf-8")
            mime = "application/json"
    except Exception as exc:
        return {"ok": False, "error": f"Failed to serialize report: {type(exc).__name__}"}

    return {
        "ok": True,
        "filename": filename,
        "mime": mime,
        "content_bytes": content_bytes,
        "row_count": len(rows),
        "format": clean_fmt,
        "report_type": report_type,
    }
