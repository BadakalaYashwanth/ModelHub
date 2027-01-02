"""Unit tests for the single tool-calling AI Agent (offline, mocked)."""

from unittest.mock import MagicMock

from src.modelhub.agent import (
    _trim_history,
    mcp_tools_to_gemini_declarations,
    run_agent_turn,
)

SAMPLE_MCP_TOOLS = [
    {
        "name": "get_prediction_history",
        "description": "Retrieve recent saved forecast records.",
        "inputSchema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "description": "Max rows"}},
        },
    }
]


def _mock_response(status_code: int, json_payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_payload
    return resp


def test_mcp_tools_to_gemini_declarations():
    decls = mcp_tools_to_gemini_declarations(SAMPLE_MCP_TOOLS)
    assert len(decls) == 1
    assert decls[0]["name"] == "get_prediction_history"
    assert decls[0]["parameters"]["type"] == "OBJECT"
    assert decls[0]["parameters"]["properties"]["limit"]["type"] == "INTEGER"


def test_missing_api_key_returns_clear_error(monkeypatch):
    monkeypatch.setattr("src.modelhub.agent.get_gemini_api_key", lambda: "")
    res = run_agent_turn("Show recent predictions", [])
    assert res["ok"] is False
    assert "GEMINI_API_KEY" in res["reply"]
    assert res["tools_used"] == []


def test_agent_executes_tool_call_and_returns_final_answer(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    tool_call_resp = _mock_response(
        200,
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "get_prediction_history",
                                    "args": {"limit": 2},
                                }
                            }
                        ]
                    }
                }
            ]
        },
    )
    final_text_resp = _mock_response(
        200,
        {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": "You have 1 recent prediction for AAPL."}]
                    }
                }
            ]
        },
    )

    mock_post = MagicMock(side_effect=[tool_call_resp, final_text_resp])
    mock_tool_call = MagicMock(return_value={"ok": True, "count": 1, "predictions": [{"ticker": "AAPL"}]})

    res = run_agent_turn(
        user_message="Show my recent predictions",
        history=[{"role": "user", "content": "Hello"}],
        tool_discover_fn=lambda: SAMPLE_MCP_TOOLS,
        tool_call_fn=mock_tool_call,
        post_fn=mock_post,
    )

    assert res["ok"] is True
    assert "AAPL" in res["reply"]
    assert len(res["tools_used"]) == 1
    assert res["tools_used"][0]["name"] == "get_prediction_history"
    mock_tool_call.assert_called_once_with("get_prediction_history", {"limit": 2})


def test_agent_blocks_unregistered_tool_calls(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    bad_call_resp = _mock_response(
        200,
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"functionCall": {"name": "drop_table", "args": {}}}
                        ]
                    }
                }
            ]
        },
    )
    final_resp = _mock_response(
        200,
        {
            "candidates": [
                {"content": {"parts": [{"text": "That action is not allowed."}]}}
            ]
        },
    )

    mock_tool_call = MagicMock()
    res = run_agent_turn(
        user_message="Drop the database",
        history=[],
        tool_discover_fn=lambda: SAMPLE_MCP_TOOLS,
        tool_call_fn=mock_tool_call,
        post_fn=MagicMock(side_effect=[bad_call_resp, final_resp]),
    )

    assert res["ok"] is True
    mock_tool_call.assert_not_called()
    assert res["tools_used"][0]["ok"] is False


def test_trim_history_limits_context_length():
    history = [{"role": "user", "content": f"msg {i}"} for i in range(30)]
    trimmed = _trim_history(history)
    assert len(trimmed) == 12
    assert trimmed[-1]["content"] == "msg 29"
