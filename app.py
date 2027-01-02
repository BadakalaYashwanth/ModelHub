import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from tensorflow.keras.models import load_model
from src.modelhub.chat_ui import render_ai_chat_tab
from utils.data_fetcher import fetch_indian_stock, fetch_us_stock
from utils.preprocess import add_technical_indicators, preprocess_for_lstm
from datetime import datetime, timedelta



# Page setup
st.set_page_config(page_title="Pro Stock Predictor", layout="wide")
st.title("📈 Professional Stock Price Predictor")

# Load stock lists
INDIAN_STOCKS = [
    # Nifty 50
    'ADANIENT.NS', 'ADANIPORTS.NS', 'ASIANPAINT.NS', 'AXISBANK.NS', 'BAJAJ-AUTO.NS',
    'BAJFINANCE.NS', 'BAJAJFINSV.NS', 'BPCL.NS', 'BHARTIARTL.NS', 'BRITANNIA.NS',
    'CIPLA.NS', 'COALINDIA.NS', 'DIVISLAB.NS', 'DRREDDY.NS', 'EICHERMOT.NS',
    'GRASIM.NS', 'HCLTECH.NS', 'HDFCBANK.NS', 'HDFCLIFE.NS', 'HEROMOTOCO.NS',
    'HINDALCO.NS', 'HINDUNILVR.NS', 'ICICIBANK.NS', 'INDUSINDBK.NS', 'INFY.NS',
    'ITC.NS', 'JSWSTEEL.NS', 'KOTAKBANK.NS', 'LT.NS', 'M&M.NS',
    'MARUTI.NS', 'NESTLEIND.NS', 'NTPC.NS', 'ONGC.NS', 'POWERGRID.NS',
    'RELIANCE.NS', 'SBILIFE.NS', 'SBIN.NS', 'SUNPHARMA.NS', 'TATACONSUM.NS',
    'TATAMOTORS.NS', 'TATASTEEL.NS', 'TECHM.NS', 'TITAN.NS', 'TCS.NS',
    'ULTRACEMCO.NS', 'UPL.NS', 'WIPRO.NS', 'HINDPETRO.NS', 'BAJAJHLDNG.NS',

    # Nifty Next 50
    'ABB.NS', 'ADANIGREEN.NS', 'ADANITRANS.NS', 'ALKEM.NS', 'AMBUJACEM.NS',
    'AUROPHARMA.NS', 'BANKBARODA.NS', 'BERGEPAINT.NS', 'BIOCON.NS', 'BOSCHLTD.NS',
    'CANBK.NS', 'CHOLAFIN.NS', 'DABUR.NS', 'DLF.NS', 'GAIL.NS',
    'GODREJCP.NS', 'HAVELLS.NS', 'ICICIPRULI.NS', 'IGL.NS', 'INDIGO.NS',
    'L&TFH.NS', 'LICI.NS', 'MCDOWELL-N.NS', 'MOTHERSUMI.NS', 'NMDC.NS',
    'PEL.NS', 'PGHH.NS', 'PIDILITIND.NS', 'PIIND.NS', 'PNB.NS',
    'RECLTD.NS', 'SAIL.NS', 'SHREECEM.NS', 'SIEMENS.NS', 'SRF.NS',
    'TORNTPHARM.NS', 'TRENT.NS', 'TVSMOTOR.NS', 'UBL.NS', 'VEDL.NS',
    'VOLTAS.NS', 'YESBANK.NS', 'ZEEL.NS', 'IDFCFIRSTB.NS', 'INDUSTOWER.NS'
]

US_STOCKS = [
    'AAPL', 'MSFT', 'AMZN', 'GOOGL', 'META', 'TSLA', 'NVDA', 'BRK.B', 'UNH', 'JNJ',
    'JPM', 'V', 'PG', 'MA', 'HD', 'XOM', 'LLY', 'CVX', 'ABBV', 'AVGO',
    'PEP', 'KO', 'MRK', 'COST', 'WMT', 'BAC', 'ADBE', 'CRM', 'ACN', 'TMO',
    'INTC', 'NKE', 'LIN', 'ABT', 'NEE', 'MCD', 'DHR', 'WFC', 'TXN', 'UNP',
    'MDT', 'MS', 'QCOM', 'HON', 'PM', 'LOW', 'IBM', 'AMGN', 'SBUX', 'INTU',

    # Nasdaq top
    'AMD', 'PYPL', 'BKNG', 'AMAT', 'CSCO', 'ADP', 'ISRG', 'VRTX', 'GILD', 'ADI',
    'REGN', 'ZM', 'MAR', 'LRCX', 'IDXX', 'ASML', 'PANW', 'CTAS', 'CDNS', 'FISV',
    'SNPS', 'EXC', 'EA', 'ILMN', 'ROST', 'NXPI', 'ORLY', 'KLAC', 'FAST', 'MNST',
    'CHTR', 'PAYX', 'MTCH', 'BIIB', 'WBA', 'ALGN', 'KHC', 'BIDU', 'NTES', 'DOCU',
    'OKTA', 'TEAM', 'CRWD', 'ZS', 'SPLK', 'DDOG', 'MDB', 'PLTR', 'ROKU', 'U'
]

# Sidebar controls
market = st.sidebar.radio("Market", ('Indian', 'US'))
ticker = st.sidebar.selectbox(
    "Select Stock",
    INDIAN_STOCKS if market == 'Indian' else US_STOCKS
)
days_to_predict = st.sidebar.slider("Days to Predict", 1, 30, 7)
show_rsi = st.sidebar.checkbox("Show RSI", True)

@st.cache_resource
def load_lstm_model():
    return load_model('lstm_model.h5')

# Cache fetched data for 1 hour to avoid hammering Yahoo Finance
@st.cache_data(ttl=3600, show_spinner=False)
def cached_fetch(ticker: str, market: str):
    """Cached wrapper around data fetchers — avoids repeated API calls."""
    fetch_func = fetch_indian_stock if market == 'Indian' else fetch_us_stock
    return fetch_func(ticker)

def create_professional_chart(historical, predictions):
    """Create interactive trading chart with indicators"""
    fig = go.Figure()
    
    # Ensure we have enough historical data
    display_days = min(60, len(historical)) if len(historical) > 0 else 0
    if display_days < 60:
        st.warning(f"Insufficient historical data (only {len(historical)} points available)")
    
    # Candlestick for historical data
    if len(historical) > 0:
        fig.add_trace(go.Candlestick(
            x=historical.index[-display_days:],
            open=historical['Open'][-display_days:],
            high=historical['High'][-display_days:],
            low=historical['Low'][-display_days:],
            close=historical['Close'][-display_days:],
            name='Price'
        ))
    
    # Prediction line with bull/bear colors
    if predictions and len(historical) > 0:
        pred_dates = [historical.index[-1] + timedelta(days=i) for i in range(days_to_predict+1)]
        for i in range(1, len(predictions)+1):
            # Get scalar values for comparison
            current_close = float(historical['Close'].iloc[-1]) if i == 1 else float(predictions[i-2])
            pred_value = float(predictions[i-1])
            
            color = 'green' if pred_value > current_close else 'red'
            fig.add_trace(go.Scatter(
                x=[pred_dates[i-1], pred_dates[i]],
                y=[current_close, pred_value],
                line=dict(color=color, width=3),
                name='Prediction',
                showlegend=(i==1)
            ))
    
    # RSI indicator if available
    if show_rsi and 'RSI' in historical.columns and len(historical) > 0:
        fig.add_trace(go.Scatter(
            x=historical.index[-display_days:],
            y=historical['RSI'][-display_days:],
            name='RSI',
            yaxis='y2',
            line=dict(color='purple', width=1)
        ))
    
    fig.update_layout(
        title=f'{ticker} Price Prediction',
        yaxis_title='Price',
        xaxis_rangeslider_visible=False,
        hovermode='x unified',
        yaxis2=dict(
            title='RSI',
            overlaying='y',
            side='right',
            range=[0, 100]
        ) if show_rsi and 'RSI' in historical.columns else {},
        template='plotly_dark',
        height=600
    )
    return fig

def predict_stock():
    try:
        with st.spinner(f"Fetching data for **{ticker}** from Yahoo Finance..."):
            data = cached_fetch(ticker, market)

        if data is None or data.empty:
            st.error(
                f"❌ Failed to fetch data for **{ticker}**.\n\n"
                "**Possible reasons:**\n"
                "- Yahoo Finance is temporarily rate-limiting this server\n"
                "- The ticker symbol may be delisted or incorrect\n"
                "- Try again in 30 seconds, or pick a different stock"
            )
            return None, None

        st.success(f"✅ Fetched {len(data)} trading days of data for {ticker}")

        processed_data = add_technical_indicators(data)
        X, _, scaler = preprocess_for_lstm(processed_data)

        if len(X) == 0:
            st.error("Not enough historical data to build LSTM sequences (need 60+ trading days).")
            return None, None

        # Make predictions
        model = load_lstm_model()
        last_sequence = X[-1].reshape(1, 60, 1)
        predictions = []

        for _ in range(days_to_predict):
            pred = model.predict(last_sequence, verbose=0)
            predictions.append(scaler.inverse_transform(pred)[0][0])
            last_sequence = np.roll(last_sequence, -1, axis=1)
            last_sequence[0, -1, 0] = pred[0][0]

        return processed_data, predictions

    except Exception as e:
        import traceback
        st.error(f"❌ Prediction error: {type(e).__name__}: {str(e)}")
        with st.expander("🔍 Full error details (for debugging)"):
            st.code(traceback.format_exc())
        return None, None

# Initialize session-level prediction cache: {(market, ticker, days): (historical, predictions)}
if "prediction_cache" not in st.session_state:
    st.session_state["prediction_cache"] = {}

# Default "Show Historical Data" to enabled whenever the user switches market or stock
current_selection = (market, ticker)
if st.session_state.get("last_selected_stock") != current_selection:
    st.session_state["last_selected_stock"] = current_selection
    st.session_state["show_historical_data"] = True

cache_key = (market, ticker, days_to_predict)

# Main app tabs: existing Dashboard + MCP AI Assistant
tab_dashboard, tab_chat = st.tabs(["📈 Dashboard", "🤖 AI Assistant"])

with tab_dashboard:
    # Main app flow: compute & cache on Predict click, restore automatically if already cached
    if st.sidebar.button("Predict"):
        with st.spinner("Generating professional analysis..."):
            historical, predictions = predict_stock()
            if historical is not None and predictions is not None:
                st.session_state["prediction_cache"][cache_key] = (historical, predictions)

    cached_result = st.session_state["prediction_cache"].get(cache_key)
    if cached_result is not None:
        historical, predictions = cached_result
        st.plotly_chart(
            create_professional_chart(historical, predictions),
            use_container_width=True
        )

        st.subheader("Prediction Summary")
        if not historical.empty:
            try:
                current_price = float(historical['Close'].iloc[-1])
                currency_sym = "$" if market == 'US' else "₹"
                price_col = f"Predicted Price ({currency_sym})"
                change_col = f"Price Change ({currency_sym})"
                pct_col = "Percentage Change"

                st.metric("Current Price", f"{currency_sym}{current_price:,.2f}")

                rows = []
                for i, price in enumerate(predictions, 1):
                    pred_price = float(price)
                    prev_close = float(current_price if i == 1 else predictions[i - 2])
                    delta = pred_price - prev_close
                    delta_pct = 0.0 if prev_close == 0 else (delta / prev_close) * 100.0
                    rows.append({
                        "Forecast Day": f"Day {i}",
                        price_col: pred_price,
                        change_col: delta,
                        pct_col: delta_pct,
                    })

                forecast_df = pd.DataFrame(rows)

                def _color_change(val: float) -> str:
                    if val > 0:
                        return "color: #22c55e; font-weight: 600;"
                    if val < 0:
                        return "color: #ef4444; font-weight: 600;"
                    return ""

                styled_df = (
                    forecast_df.style
                    .format({
                        price_col: f"{currency_sym}{{:,.2f}}",
                        change_col: f"{currency_sym}{{:+,.2f}}",
                        pct_col: "{:+.2f}%",
                    })
                    .map(_color_change, subset=[change_col, pct_col])
                    .set_properties(
                        subset=[price_col, change_col, pct_col],
                        **{"text-align": "right"},
                    )
                )

                st.dataframe(styled_df, use_container_width=True, hide_index=True)
            except Exception as e:
                st.error(f"Error displaying results: {str(e)}")

    # Historical data toggle (below Prediction Summary, enabled by default per stock)
    show_historical = st.checkbox("Show Historical Data", key="show_historical_data")
    if show_historical:
        data = cached_result[0] if cached_result is not None else cached_fetch(ticker, market)
        if data is not None:
            st.dataframe(data.tail(), use_container_width=True)
        else:
            st.error("❌ No data available for this ticker")

with tab_chat:
    render_ai_chat_tab()

# Refresh note
st.sidebar.caption(f"Data as of {datetime.now().strftime('%Y-%m-%d %H:%M')}")