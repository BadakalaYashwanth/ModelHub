"""
src/modelhub/chat_ui.py
-----------------------
Streamlit AI Chat tab component powered by the single tool-calling AI Agent
connected to the read-only Stock Market MCP Server.
"""

import streamlit as st

from src.modelhub.agent import run_agent_turn
from src.modelhub.config import get_config_status


def render_ai_chat_tab() -> None:
    """Render the AI Assistant chat interface with session history."""
    st.subheader("AI Stock Analytics Assistant")
    st.caption(
        "Ask natural-language questions about supported tickers, historical prices, "
        "technical indicators, data quality, pipeline health, or recent predictions. "
        "Powered by the read-only ModelHub MCP Server."
    )

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    status = get_config_status()
    col_info, col_clear = st.columns([4, 1])
    with col_info:
        if status["gemini_configured"]:
            st.caption(
                f"Gemini configured via `{status['gemini_key_source']}` · "
                f"Model: `{status['gemini_model']}`"
            )
        else:
            st.warning(
                "AI Assistant is not configured yet. Set `GEMINI_API_KEY` in "
                "`.env`, environment variables, or Streamlit Secrets."
            )
    with col_clear:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            tools_used = msg.get("tools_used") or []
            if tools_used:
                with st.expander("MCP Tools Used"):
                    for item in tools_used:
                        status = "OK" if item.get("ok") else "Error"
                        st.caption(f"- `{item['name']}({item.get('args', {})})` — {status}")

    prompt = st.chat_input("Ask about TCS, RELIANCE.NS, AAPL, pipeline health, or recent predictions...")
    if not prompt:
        return

    with st.chat_message("user"):
        st.markdown(prompt)

    prior_history = list(st.session_state.chat_messages)
    st.session_state.chat_messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Thinking and querying read-only MCP tools..."):
            result = run_agent_turn(user_message=prompt, history=prior_history)

        reply = result["reply"]
        tools_used = result.get("tools_used") or []
        if result.get("ok"):
            st.markdown(reply)
        else:
            st.warning(reply)

        if tools_used:
            with st.expander("MCP Tools Used"):
                for item in tools_used:
                    status = "OK" if item.get("ok") else "Error"
                    st.caption(f"- `{item['name']}({item.get('args', {})})` — {status}")

    st.session_state.chat_messages.append(
        {"role": "assistant", "content": reply, "tools_used": tools_used}
    )
