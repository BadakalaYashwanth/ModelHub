"""
src/modelhub/agent.py
---------------------
Single tool-calling AI Agent backed by Google Gemini REST API (requests)
and the existing read-only ModelHub MCP Server over stdio.
"""

import logging
import os
from typing import Any, Callable

import requests

from src.modelhub.mcp_client import discover_mcp_tools, invoke_mcp_tool

logger = logging.getLogger("modelhub.agent")

DEFAULT_MODEL = "gemini-2.5-flash"
MAX_TOOL_STEPS = 5
MAX_HISTORY_MESSAGES = 12
REQUEST_TIMEOUT_SEC = 30

SYSTEM_INSTRUCTION = (
    "You are the ModelHub Stock Analytics Assistant. "
    "You ONLY answer questions using real data returned by the connected read-only MCP tools. "
    "Never fabricate stock prices, forecasts, percentages, or database records. "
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
    "Keep responses concise, structured, and easy to read. "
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
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {
            "ok": False,
            "reply": (
                "AI Assistant is not configured yet. Please set `GEMINI_API_KEY` "
                "in your environment (see `.env.example`) and restart Streamlit."
            ),
            "tools_used": [],
        }

    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )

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

        try:
            resp = post_fn(
                endpoint,
                params={"key": api_key},
                json=payload,
                timeout=REQUEST_TIMEOUT_SEC,
            )
            if resp.status_code == 429:
                return {
                    "ok": False,
                    "reply": "AI provider rate limit reached. Please wait a moment and try again.",
                    "tools_used": tools_used,
                }
            if resp.status_code >= 400:
                logger.warning("LLM provider returned HTTP %d", resp.status_code)
                return {
                    "ok": False,
                    "reply": f"AI provider error (HTTP {resp.status_code}). Please check your API key and model name.",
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
