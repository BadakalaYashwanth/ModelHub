"""
src/modelhub/agent.py
---------------------
Single tool-calling AI Agent backed by Google Gemini REST API (requests)
and the existing read-only ModelHub MCP Server over stdio.
"""

import logging
import os
import time
from typing import Any, Callable

import requests

from src.modelhub.config import get_gemini_api_key, get_gemini_model
from src.modelhub.mcp_client import discover_mcp_tools, invoke_mcp_tool

logger = logging.getLogger("modelhub.agent")

DEFAULT_MODEL = "gemini-2.5-flash"
MAX_TOOL_STEPS = 5
MAX_HISTORY_MESSAGES = 12
REQUEST_TIMEOUT_SEC = (10, 45)  # (connect_timeout, read_timeout)
MAX_NETWORK_RETRIES = 2

SYSTEM_INSTRUCTION = (
    "You are the ModelHub Stock Analytics Assistant. "
    "You ONLY answer questions using real data returned by the connected read-only MCP tools "
    "and resources. Never fabricate stock prices, forecasts, percentages, or database records. "
    "Understand flexible natural-language questions, multi-part requests, and follow-up "
    "references (such as 'that stock', 'the previous result', or 'compare them'). "
    "Follow the user's requested output format when specified (e.g. Markdown table, valid "
    "JSON only, concise summary, numbered list, or detailed explanation). "
    "Use `compare_stocks_performance` to compare two or more stocks over equivalent periods, "
    "`explain_stock_forecast` to explain daily LSTM forecast differences, percentages, and "
    "high/low days, and `compare_stock_forecasts` to compare forecast movements across stocks. "
    "Use `inspect_database_data_quality`, `get_pipeline_health_report`, and "
    "`inspect_quarantined_records` to answer data quality, duplicate, missing-value, "
    "pipeline status, failed-run, and quarantine questions. "
    "When a user asks to export or download a CSV/JSON report, retrieve the real data with "
    "the appropriate MCP tool first; if essential details such as ticker or data type are "
    "missing, ask for clarification instead of guessing. "
    "For natural-language database questions, generate a single read-only SELECT query "
    "matching the actual schema from `modelhub://schema` and run it via "
    "`run_readonly_sql_query`. Never claim a query was executed unless the tool confirms it. "
    "Always distinguish historical market data from model-generated LSTM estimates, "
    "clearly label forecasts as estimates rather than guaranteed future prices, and never "
    "present price movement or correlation as proof of causation. "
    "If a user asks for something not covered by the available tools (such as modifying data "
    "or running arbitrary SQL), clearly explain the limitation. "
    "Do not give financial advice; remind users that forecasts are educational."
)


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip JSON Schema keys not accepted by Gemini functionDeclarations."""
    allowed = {"type", "description", "properties", "required", "items", "enum"}
    out: dict[str, Any] = {}
    for key, val in (schema or {}).items():
        if key not in allowed:
            continue
        if key == "properties" and isinstance(val, dict):
            out[key] = {k: _clean_schema(v) for k, v in val.items() if isinstance(v, dict)}
        elif key == "items" and isinstance(val, dict):
            out[key] = _clean_schema(val)
        elif key == "type" and isinstance(val, str):
            out[key] = val.upper()
        else:
            out[key] = val
    if "type" not in out:
        out["type"] = "OBJECT"
    return out


def mcp_tools_to_gemini_declarations(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert MCP tool definitions into Gemini functionDeclarations."""
    declarations = []
    for tool in tools:
        declarations.append(
            {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": _clean_schema(tool.get("inputSchema", {})),
            }
        )
    return declarations


def _trim_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep only the most recent messages to bound token usage."""
    return history[-MAX_HISTORY_MESSAGES:]


_FALLBACK_MODEL_PRIORITY = (
    "gemini-flash-latest",
    "gemini-2.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-2.5-pro",
    "gemini-pro-latest",
)


def _pick_fallback_model(current_model: str, available: list[str]) -> str | None:
    """Choose a verified compatible fallback model excluding the one that returned 404."""
    avail_set = {m for m in available if m != current_model}
    for candidate in _FALLBACK_MODEL_PRIORITY:
        if candidate in avail_set:
            return candidate
    for candidate in sorted(avail_set):
        if "flash" in candidate and "tts" not in candidate and "image" not in candidate:
            return candidate
    return None


def _configure_endpoint(model: str) -> tuple[str, str]:
    clean = model.strip()
    if clean.startswith("models/"):
        clean = clean[len("models/") :]
    return clean, (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{clean}:generateContent"
    )


def run_agent_turn(
    user_message: str,
    history: list[dict[str, str]],
    tool_discover_fn: Callable[[], list[dict[str, Any]]] = discover_mcp_tools,
    tool_call_fn: Callable[[str, dict[str, Any]], dict[str, Any]] = invoke_mcp_tool,
    post_fn: Callable[..., requests.Response] = requests.post,
) -> dict[str, Any]:
    """
    Execute a single conversational turn with bounded MCP tool calling.

    Returns:
        {"ok": bool, "reply": str, "tools_used": list[dict]}
    """
    api_key = get_gemini_api_key()
    if not api_key:
        return {
            "ok": False,
            "reply": (
                "AI Assistant is not configured yet. Please set `GEMINI_API_KEY` "
                "in your environment, `.env`, or Streamlit Secrets and restart Streamlit."
            ),
            "tools_used": [],
        }

    model, endpoint = _configure_endpoint(get_gemini_model())
    fallback_attempted = False

    try:
        mcp_tools = tool_discover_fn()
    except Exception:
        logger.exception("Failed to discover tools from MCP server")
        return {
            "ok": False,
            "reply": "Unable to connect to the read-only Stock Market MCP Server.",
            "tools_used": [],
        }

    allowed_names = {t["name"] for t in mcp_tools}
    declarations = mcp_tools_to_gemini_declarations(mcp_tools)

    contents: list[dict[str, Any]] = []
    for msg in _trim_history(history):
        role = "model" if msg.get("role") == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": str(msg.get("content", ""))}]})
    contents.append({"role": "user", "parts": [{"text": str(user_message)}]})

    tools_used: list[dict[str, Any]] = []

    for _ in range(MAX_TOOL_STEPS):
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
            "contents": contents,
        }
        if declarations:
            payload["tools"] = [{"functionDeclarations": declarations}]

        resp = None
        last_exc: Exception | None = None
        for attempt in range(MAX_NETWORK_RETRIES + 1):
            try:
                resp = post_fn(
                    endpoint,
                    headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                    json=payload,
                    timeout=REQUEST_TIMEOUT_SEC,
                )
                last_exc = None
                if resp.status_code in (500, 503) and attempt < MAX_NETWORK_RETRIES:
                    time.sleep(2 ** attempt)
                    continue
                break
            except requests.Timeout as exc:
                last_exc = exc
                logger.warning("Gemini request timed out (attempt %d/%d)", attempt + 1, MAX_NETWORK_RETRIES + 1)
                if attempt < MAX_NETWORK_RETRIES:
                    time.sleep(2 ** attempt)
                    continue
            except requests.RequestException as exc:
                last_exc = exc
                logger.warning("Gemini network error (attempt %d/%d): %s", attempt + 1, MAX_NETWORK_RETRIES + 1, type(exc).__name__)
                if attempt < MAX_NETWORK_RETRIES:
                    time.sleep(2 ** attempt)
                    continue

        if last_exc is not None or resp is None:
            if isinstance(last_exc, requests.Timeout):
                msg = "The request to Gemini timed out. Please try again."
            elif isinstance(last_exc, requests.exceptions.SSLError):
                msg = "SSL certificate error while connecting to Gemini."
            else:
                msg = "Network connection error while contacting Gemini. Check your internet/DNS and try again."
            return {"ok": False, "reply": msg, "tools_used": tools_used}

        try:
            if resp.status_code == 429:
                return {
                    "ok": False,
                    "reply": "AI provider rate limit or quota reached (HTTP 429). Please wait and try again.",
                    "tools_used": tools_used,
                }
            if resp.status_code in (401, 403):
                return {
                    "ok": False,
                    "reply": f"AI provider authentication/permission error (HTTP {resp.status_code}). Check your GEMINI_API_KEY permissions.",
                    "tools_used": tools_used,
                }
            if resp.status_code == 404:
                if not fallback_attempted:
                    fallback_attempted = True
                    try:
                        alt = _pick_fallback_model(model, list_available_models())
                    except Exception:
                        alt = None
                    if alt:
                        logger.warning(
                            "Model '%s' returned HTTP 404; retrying with verified fallback '%s'",
                            model,
                            alt,
                        )
                        model, endpoint = _configure_endpoint(alt)
                        resp = post_fn(
                            endpoint,
                            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                            json=payload,
                            timeout=REQUEST_TIMEOUT_SEC,
                        )
                        if resp.status_code == 200:
                            data = resp.json()
                        else:
                            return {
                                "ok": False,
                                "reply": (
                                    f"Gemini model '{model}' also failed (HTTP {resp.status_code}). "
                                    "Run `python -m src.modelhub.agent --list-models` and update `GEMINI_MODEL` in `.env`."
                                ),
                                "tools_used": tools_used,
                            }
                    else:
                        return {
                            "ok": False,
                            "reply": (
                                f"Gemini model '{model}' or endpoint was not found (HTTP 404). "
                                "Run `python -m src.modelhub.agent --list-models` and update `GEMINI_MODEL` in `.env`."
                            ),
                            "tools_used": tools_used,
                        }
                else:
                    return {
                        "ok": False,
                        "reply": (
                            f"Gemini model '{model}' or endpoint was not found (HTTP 404). "
                            "Run `python -m src.modelhub.agent --list-models` and update `GEMINI_MODEL` in `.env`."
                        ),
                        "tools_used": tools_used,
                    }
            if resp.status_code == 400:
                return {
                    "ok": False,
                    "reply": "Invalid request sent to Gemini (HTTP 400). Please try rephrasing or shortening your message.",
                    "tools_used": tools_used,
                }
            if resp.status_code >= 500:
                return {
                    "ok": False,
                    "reply": f"Gemini service temporarily unavailable (HTTP {resp.status_code}). Please try again shortly.",
                    "tools_used": tools_used,
                }
            if resp.status_code >= 400:
                logger.warning("LLM provider returned HTTP %d", resp.status_code)
                return {
                    "ok": False,
                    "reply": f"AI provider error (HTTP {resp.status_code}).",
                    "tools_used": tools_used,
                }
            data = resp.json()
        except requests.RequestException:
            logger.exception("Network error contacting AI provider")
            return {
                "ok": False,
                "reply": "Network error while contacting the AI provider. Please try again.",
                "tools_used": tools_used,
            }

        candidates = data.get("candidates") or []
        if not candidates:
            return {
                "ok": False,
                "reply": "The AI model returned an empty response. Please rephrase your question.",
                "tools_used": tools_used,
            }

        parts = candidates[0].get("content", {}).get("parts", [])
        function_calls = [p["functionCall"] for p in parts if "functionCall" in p]

        if not function_calls:
            text_parts = [p["text"] for p in parts if "text" in p]
            reply = "\n".join(text_parts).strip() or "No answer generated."
            return {"ok": True, "reply": reply, "tools_used": tools_used}

        contents.append({"role": "model", "parts": parts})

        response_parts = []
        for fc in function_calls:
            fn_name = str(fc.get("name", ""))
            fn_args = fc.get("args") if isinstance(fc.get("args"), dict) else {}

            if fn_name not in allowed_names:
                tool_result = {"ok": False, "error": f"Tool '{fn_name}' is not allowed."}
            else:
                try:
                    tool_result = tool_call_fn(fn_name, fn_args)
                except Exception:
                    logger.exception("MCP tool '%s' failed", fn_name)
                    tool_result = {"ok": False, "error": f"Tool '{fn_name}' execution failed."}

            tools_used.append({"name": fn_name, "args": fn_args, "ok": bool(tool_result.get("ok", True))})
            response_parts.append(
                {
                    "functionResponse": {
                        "name": fn_name,
                        "response": {"result": tool_result},
                    }
                }
            )

        contents.append({"role": "user", "parts": response_parts})

    return {
        "ok": False,
        "reply": "Stopped after reaching the maximum number of tool calls. Please ask a more specific question.",
        "tools_used": tools_used,
    }


def list_available_models() -> list[str]:
    """Query the Gemini API for models supporting generateContent using the configured key."""
    api_key = get_gemini_api_key()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    resp = requests.get(
        "https://generativelanguage.googleapis.com/v1beta/models",
        headers={"x-goog-api-key": api_key},
        timeout=REQUEST_TIMEOUT_SEC,
    )
    resp.raise_for_status()
    models = resp.json().get("models", [])
    return [
        m["name"].removeprefix("models/")
        for m in models
        if "generateContent" in (m.get("supportedGenerationMethods") or [])
    ]


if __name__ == "__main__":
    import sys

    if "--list-models" in sys.argv:
        try:
            for name in list_available_models():
                print(name)
        except Exception as exc:
            print(f"Failed to list models: {type(exc).__name__}: {exc}", file=sys.stderr)
            raise SystemExit(1)
