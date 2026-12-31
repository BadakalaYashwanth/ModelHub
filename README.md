# 📈 ModelHub — Stock Price Predictor & Analytics Platform

> A Streamlit-based stock price prediction and analytics application powered by an LSTM neural network, interactive Plotly charts, a read-only **Model Context Protocol (MCP)** server (`FastMCP`), and a single tool-calling **AI Agent**. Supports **Indian (NSE)** and **US** markets.

![Python](https://img.shields.io/badge/Python-3.10--3.12-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?logo=streamlit)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12%2B-orange?logo=tensorflow)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🖼️ Screenshots

| Dashboard | Prediction Chart |
|-----------|-----------------|
| ![Dashboard](https://github.com/user-attachments/assets/95319b22-648d-4ba6-aa69-05746d99443d) | ![Chart](https://github.com/user-attachments/assets/9f391de9-b4f4-4090-9990-78b32b227b78) |

---

## ✨ Implemented Features

### Streamlit Dashboard (`app.py`)
- **Dual Market Support:** Indian (NSE) and US stock selection with 200+ symbols.
- **Interactive Prediction Chart:** Plotly dark-theme candlestick chart with color-coded forecast segments (green/red) and optional **RSI** overlay.
- **Configurable Forecast Horizon:** Choose 1–30 days to predict.
- **Structured Prediction Summary Table:** Displayed directly below the graph with `Forecast Day`, `Predicted Price (₹/$)`, `Price Change (₹/$)`, and `Percentage Change` (color-coded green/red).
- **Automatic Historical Data Display:** `Show Historical Data` is positioned below the Prediction Summary table and enabled by default whenever you switch to a different stock (manual toggle respected for the current stock).
- **Session-Level Caching:** Stores `(historical, predictions)` in `st.session_state["prediction_cache"]` keyed by `(market, ticker, days_to_predict)`. Returning to a previously searched stock restores its graph, summary table, and historical data without re-fetching or re-running the LSTM.

### Read-Only MCP Server & AI Agent Modules
- **Read-Only MCP Server (`mcp_server/server.py`):** Built with `FastMCP` using **`stdio` transport** and `stderr`-only logging.
  - **Tools (7):**
    - `compare_stocks_performance` — Compares 2+ stocks over equivalent overlapping date ranges.
    - `explain_stock_forecast` — Computes daily differences, % changes, direction, and high/low forecast days.
    - `compare_stock_forecasts` — Ranks LSTM forecast movements across multiple stocks.
    - `inspect_database_data_quality` — Checks `daily_prices` for missing values, duplicates, and invalid rows (`?mode=ro`).
    - `get_pipeline_health_report` — Reads `pipeline_runs` execution status and failures (`?mode=ro`).
    - `inspect_quarantined_records` — Summarizes quarantined CSV files in `data/quarantine/`.
    - `run_readonly_sql_query` — Executes validated single `SELECT`/`WITH` queries only (table allowlist, comment/multi-statement block, `LIMIT` cap, 5s timeout, SQLite `?mode=ro`).
  - **Resources (4):**
    - `modelhub://schema` — Actual database schema from `sql/schema.sql` or read-only SQLite introspection.
    - `modelhub://stocks/indian` — Supported Indian (NSE) ticker list.
    - `modelhub://stocks/us` — Supported US ticker list.
    - `modelhub://analytics-queries` — Verified SQL analytics queries (when `sql/analytics_queries.sql` is present).
- **AI Agent & Chat UI (`src/modelhub/agent.py`, `src/modelhub/chat_ui.py`):** Single tool-calling Google Gemini agent connected via `src/modelhub/mcp_client.py` (`stdio`). *Note: `render_ai_chat_tab()` is implemented as a modular component and not yet wired into `app.py`.*
- **Report Builder (`src/modelhub/report_builder.py`):** Serializes actual MCP tool payloads into validated downloadable **CSV** and **JSON** reports.

---

## 🏗️ Project Structure

```text
ModelHub/
├── app.py                        # Main Streamlit dashboard
├── models.py                     # LSTM model architecture (build_lstm_model)
├── stock_lists.py                # Supported Indian & US ticker symbols
├── lstm_model.h5                 # Pre-trained LSTM weights (trained on RELIANCE.NS)
├── requirements.txt              # Core runtime dependencies
├── .env.example                  # Environment variable template (no secrets)
├── DEPLOYMENT.md                 # Deployment & operations guide
│
├── utils/
│   ├── __init__.py
│   ├── data_fetcher.py           # yfinance wrappers with retry & fallback
│   └── preprocess.py             # Technical indicators & LSTM sequence builder
│
├── mcp_server/
│   ├── server.py                 # Unified read-only FastMCP server (stdio)
│   ├── resources.py              # Read-only MCP resources
│   └── tools/
│       ├── analytics_tools.py    # Stock comparison & forecast explanation tools
│       ├── monitoring_tools.py   # Data quality, pipeline health & quarantine tools
│       └── sql_tools.py          # Validated read-only NL-to-SQL tool
│
├── src/modelhub/
│   ├── agent.py                  # Single tool-calling AI Agent (Gemini REST)
│   ├── analytics.py              # Stock comparison & forecast explanation logic
│   ├── chat_ui.py                # Modular Streamlit AI Chat tab component
│   ├── mcp_client.py             # MCP stdio client
│   ├── monitoring.py             # Read-only SQLite data quality & pipeline checks
│   ├── report_builder.py         # CSV/JSON report serializer
│   └── sql_guard.py              # Read-only SQL validator & executor
│
├── data/
│   └── history.sqlite            # Local SQLite database (gitignored)
│
└── tests/
    ├── test_agent.py
    ├── test_rank3_analytics.py
    ├── test_rank4_monitoring.py
    ├── test_rank5_reports.py
    ├── test_rank6_resources.py
    ├── test_rank7_sql.py
    └── test_integration_rank8.py
```

---

## ⚙️ Tech Stack

- **UI & Charts:** Streamlit (`>=1.32.0`), Plotly (`>=5.18.0`)
- **ML & Data:** TensorFlow / Keras (`>=2.12.0`), NumPy (`>=1.24.0`), pandas (`>=2.0.0`), scikit-learn (`>=1.3.0`), yfinance (`>=0.2.36`), requests (`>=2.31.0`)
- **Database:** SQLite (`sqlite3`, read-only `?mode=ro` for MCP tools)
- **MCP & AI Agent:** `mcp>=1.2.0` (`FastMCP`, `stdio` transport), Google Gemini REST API
- **Testing:** `pytest>=7.4.0`

---

## 🚀 Quick Start

### 1. Clone the repository
```bat
git clone https://github.com/BadakalaYashwanth/ModelHub.git
cd ModelHub
```

### 2. Create & activate a virtual environment
```bat
python -m venv venv
venv\Scripts\activate
```
*(Python 3.10–3.12 is recommended for TensorFlow compatibility.)*

### 3. Install dependencies
```bat
pip install --upgrade pip
pip install -r requirements.txt
pip install mcp>=1.2.0 pytest>=7.4.0
```

### 4. Configure environment variables (optional, for AI Agent)
Copy `.env.example` to `.env` and set your own `GEMINI_API_KEY`. Never commit `.env` to Git.

### 5. Run the Streamlit app
```bat
streamlit run app.py
```

### 6. Start the standalone read-only MCP Server (stdio)
```bat
python -m mcp_server.server
```

---

## 🕹️ Usage

1. Launch the app with `streamlit run app.py`.
2. Select **Indian** or **US** market in the sidebar.
3. Choose a stock ticker and set **Days to Predict** (1–30).
4. Toggle **Show RSI** if desired.
5. Click **Predict** to view the interactive candlestick chart.
6. Review the **Prediction Summary** table directly below the chart.
7. View the **Historical Data** table directly below the summary (enabled automatically for each newly selected stock).
8. Switch to another stock and return to a previously searched stock to restore its cached results automatically.

---

## 🧪 Running Tests

```bat
python -m pytest -v tests/test_agent.py tests/test_rank3_analytics.py tests/test_rank4_monitoring.py tests/test_rank5_reports.py tests/test_rank6_resources.py tests/test_rank7_sql.py tests/test_integration_rank8.py
```

For deployment details, see [DEPLOYMENT.md](DEPLOYMENT.md).

---

## ⚠️ Disclaimer

All LSTM predictions are **model-generated estimates for educational purposes only**, not guaranteed future prices or financial advice. The included `lstm_model.h5` was trained on a single ticker (`RELIANCE.NS`).

---

## 📄 License

This project is licensed under the **MIT License**.

> Built by [BadakalaYashwanth](https://github.com/BadakalaYashwanth)
