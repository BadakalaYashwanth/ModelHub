# ModelHub — Deployment & Operations Guide

## 1. Prerequisites
- **Python:** 3.10 – 3.12 recommended (for TensorFlow compatibility).
- **OS:** Windows, macOS, or Linux.
- **API Key (optional, required for AI Chat tab):** Google Gemini API key (`GEMINI_API_KEY`).

## 2. Clean Local Setup
```bat
git clone https://github.com/BadakalaYashwanth/ModelHub.git
cd ModelHub
python -m venv venv
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pip install mcp>=1.2.0 pytest>=7.4.0
```

## 3. Environment Variables
Copy `.env.example` to `.env` (or configure secrets in your hosting platform) and set:
- `GEMINI_API_KEY`: Your Gemini API key for the AI Chat tab.
- `GEMINI_MODEL`: Defaults to `gemini-2.5-flash`.
- `SQLITE_DB_PATH`: Defaults to `data/history.sqlite`.
- For MySQL: set `DB_BACKEND=mysql` and `MYSQL_*` using a **read-only MySQL user**:
  ```sql
  CREATE USER 'modelhub_ro'@'%' IDENTIFIED BY 'strong_password';
  GRANT SELECT ON modelhub.* TO 'modelhub_ro'@'%';
  FLUSH PRIVILEGES;
  ```

## 4. Running & Testing
```bat
:: Run all Rank 2–8 automated tests
python -m pytest -v tests/test_agent.py tests/test_rank3_analytics.py tests/test_rank4_monitoring.py tests/test_rank5_reports.py tests/test_rank6_resources.py tests/test_rank7_sql.py tests/test_integration_rank8.py

:: Start the standalone read-only MCP Server (stdio)
python -m mcp_server.server

:: Start the Streamlit dashboard
streamlit run app.py
```

## 5. Recommended Deployment Architecture
- **Streamlit Community Cloud (simplest, single-container):** Hosts `app.py` and spawns the `stdio` MCP server (`python -m mcp_server.server`) as a local subprocess in the same container. Store `GEMINI_API_KEY` and any `MYSQL_*` values in Streamlit Cloud **Secrets**.
- **Separate Service Hosting (note on transport):** The current MCP server uses **`stdio` transport**, which only works between processes on the same host/container. Do **not** assume `stdio` works across separately hosted containers; if splitting Streamlit and MCP into separate services later, add MCP Streamable HTTP transport with authentication.
- **Persistent storage:** On ephemeral cloud containers (like Streamlit Community Cloud), local `data/history.sqlite` resets on redeploy. Use hosted MySQL for persistent history and pipeline audit logs.

## 6. Troubleshooting
| Symptom | Cause / Fix |
|---|---|
| `GEMINI_API_KEY` warning in AI Chat | Set `GEMINI_API_KEY` in environment / Secrets and restart Streamlit. |
| `Unable to connect to the read-only Stock Market MCP Server` | Verify `mcp>=1.2.0` is installed and run `python -m mcp_server.server` to check stderr output. |
| `Database file not found` | Ensure `SQLITE_DB_PATH` points to an existing `.sqlite` file (default `data/history.sqlite`). |
| `Forbidden SQL keyword` / `Table not in approved schema` | Expected read-only security guardrail from `src/modelhub/sql_guard.py`. |
