
import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import torch
import torch.nn as nn
import plotly.graph_objects as go
import plotly.express as px

from sentiment_engine import analyze_news
from datetime import date
from database_engine import (STORAGE_MODE, add_to_watchlist, get_watchlist, remove_from_watchlist,
    add_holding, update_holding, remove_holding, add_price_alert, reset_price_alert, remove_price_alert)
from watchlist_engine import get_watchlist_overview, get_stock_quote
from portfolio_engine import get_portfolio_overview, get_portfolio_summary, get_portfolio_allocation
from alert_engine import get_alert_overview, monitor_price_alerts, get_alert_summary
from market_engine import get_market_overview
from report_engine import (generate_stock_report, generate_portfolio_report, generate_watchlist_report, generate_alert_report)


from forecast_engine import (
    generate_forecast,
    evaluate_forecast
)

from analytics_engine import (
    compare_stocks,
    calculate_risk,
    calculate_portfolio,
    calculate_investment,
    get_comparison_data
)


# ==========================================
# WEBSITE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="StockPredict AI 6.0",
    page_icon="📈",
    layout="wide"
)

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_DIR = os.path.join(BASE_DIR, "models")


# ==========================================
# WEBSITE DESIGN
# ==========================================

st.markdown("""
<style>
/* Swiss editorial system: legibility, alignment and a single action accent. */
:root {
    --swiss-paper: #ffffff;
    --swiss-ink: #171717;
    --swiss-muted: #5d5d5d;
    --swiss-surface: #f4f4f2;
    --swiss-line: #d1d1ce;
    --swiss-accent: #e30613;
    --swiss-action: #c90814;
    --swiss-font: "Host Grotesk", "Helvetica Neue", Arial, sans-serif;
}

.stApp {
    background: var(--swiss-paper);
    color: var(--swiss-ink);
}

[data-testid="stMainBlockContainer"] {
    max-width: 1600px;
    padding: 3rem clamp(1.25rem, 3.5vw, 4rem) 3rem;
}

[data-testid="stSidebar"] {
    background: var(--swiss-surface);
    border-right: 1px solid var(--swiss-line);
}

[data-testid="stSidebarContent"] {
    padding-top: 0.5rem;
}

[data-testid="stDecoration"] {
    background: var(--swiss-accent);
}

.stApp h1, .stApp h2, .stApp h3, .stApp p,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"],
[data-testid="stMetricDelta"], [data-baseweb="tab"] {
    font-family: var(--swiss-font);
}

.stApp h1 {
    font-size: clamp(2.7rem, 4.5vw, 4.6rem);
    line-height: 0.98;
    letter-spacing: -0.065em;
    font-weight: 700;
    padding: 0;
}

.stApp h2, .stApp h3 {
    font-weight: 700;
    letter-spacing: -0.045em;
    line-height: 1.15;
}

.stApp h2 { font-size: clamp(1.65rem, 2.7vw, 2.35rem); }
.stApp h3 { font-size: clamp(1.25rem, 1.8vw, 1.6rem); }

[data-testid="stSidebar"] h1 {
    font-size: 1.85rem;
    line-height: 1.05;
}

[data-testid="stSidebar"] h2 {
    font-size: 1.2rem;
    letter-spacing: -0.035em;
}

[data-testid="stCaptionContainer"] { opacity: 1 !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
    color: var(--swiss-muted) !important;
    font-size: 0.85rem;
    line-height: 1.5;
}

[data-testid="stWidgetLabel"] p {
    font-weight: 600;
    font-size: 0.875rem;
}

[data-testid="stMetric"] {
    background: var(--swiss-paper);
    border-top: 2px solid var(--swiss-ink);
    padding: 0.8rem 0.25rem 1rem 0;
    border-radius: 0;
    min-width: 0;
}

[data-testid="stMetricLabel"] {
    color: var(--swiss-muted);
    font-size: 0.85rem;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    font-size: clamp(1.35rem, 2.3vw, 2.25rem);
    font-weight: 700;
    line-height: 1.05;
    letter-spacing: -0.055em;
    font-variant-numeric: tabular-nums;
}

[data-testid="stMetricValue"] > div {
    overflow: visible;
    white-space: normal;
    text-overflow: clip;
    overflow-wrap: anywhere;
}

.st-key-market_snapshot {
    border-top: 5px solid var(--swiss-ink);
    padding-top: 1rem;
    margin-top: 0.45rem;
}

.st-key-market_snapshot [data-testid="stMetric"] {
    border-top: 0;
    padding-top: 0.15rem;
}

.st-key-market_snapshot [data-testid="stColumn"]:first-child
[data-testid="stMetricValue"] {
    font-size: clamp(2.65rem, 5.1vw, 5rem);
    line-height: 0.97;
}

[data-testid="stButton"] button,
[data-testid="stFormSubmitButton"] button,
[data-testid="stDownloadButton"] button {
    font-family: var(--swiss-font);
    font-weight: 600;
    min-height: 44px;
    padding: 0.6rem 1rem;
    border: 1px solid var(--swiss-ink);
    border-radius: 0;
    background: var(--swiss-ink);
    color: white;
    transition: background-color 120ms ease, border-color 120ms ease;
}

[data-testid="stButton"] button:hover,
[data-testid="stFormSubmitButton"] button:hover,
[data-testid="stDownloadButton"] button:hover {
    background: var(--swiss-action);
    border-color: var(--swiss-action);
    color: white;
}

[data-testid="stButton"] button[kind="primary"],
[data-testid="stFormSubmitButton"] button[kind="primary"] {
    background: var(--swiss-action);
    border-color: var(--swiss-action);
}

[data-testid="stButton"] button:disabled,
[data-testid="stFormSubmitButton"] button:disabled,
[data-testid="stDownloadButton"] button:disabled {
    background: var(--swiss-surface);
    border-color: var(--swiss-line);
    color: var(--swiss-muted);
}

[data-testid="stSidebar"] [data-testid="stButton"] button {
    width: 100%;
}

button:focus-visible, a:focus-visible, [role="tab"]:focus-visible {
    outline: 3px solid var(--swiss-action);
    outline-offset: 3px;
}

[data-baseweb="select"] > div,
[data-baseweb="input"], [data-baseweb="base-input"],
[data-baseweb="textarea"], [data-baseweb="tag"],
[data-testid="stForm"], [data-testid="stAlert"],
[data-testid="stDataFrame"] {
    border-radius: 0 !important;
    box-shadow: none;
}

[data-baseweb="select"] > div,
[data-baseweb="input"], [data-baseweb="base-input"] {
    min-height: 44px;
}

[data-testid="stForm"] {
    border: 1px solid var(--swiss-line);
    border-top: 3px solid var(--swiss-ink);
    padding: 1.25rem;
}

[role="tablist"] {
    gap: 0;
    border-bottom: 2px solid var(--swiss-ink);
    padding-bottom: 0;
}

[role="tab"] {
    padding: 0.75rem 1rem;
    min-height: 48px;
    font-weight: 600;
    color: var(--swiss-muted);
    border-radius: 0;
}

[role="tab"][aria-selected="true"] {
    color: var(--swiss-action);
    background: var(--swiss-surface);
}

[role="tab"] p {
    font-size: 0.9rem;
    font-weight: 600;
    white-space: nowrap;
}

[role="tabpanel"] {
    padding-top: 1.2rem;
}

[data-testid="stPlotlyChart"] {
    border-top: 1px solid var(--swiss-line);
    padding-top: 0.5rem;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--swiss-line);
}

.stApp hr { border-color: var(--swiss-line); }
[data-testid="stSidebar"] hr { margin: 0.75rem 0; }
[data-testid="stSidebar"] [data-testid="stButton"] { width: 100%; }
[data-testid="stSidebar"] [data-testid="stButton"] button { width: 100% !important; }
[data-testid="stAlertContainer"] { border-radius: 0 !important; }
[data-testid="stCaptionContainer"] span { color: var(--swiss-muted) !important; }

@media (max-width: 640px) {
    [data-testid="stMainBlockContainer"] {
        padding: 3rem 1rem 2rem;
    }
    .stApp h1 { font-size: clamp(2.4rem, 11vw, 3.3rem); }
    .st-key-market_snapshot { border-top-width: 4px; padding-top: 0.65rem; }
    .st-key-market_snapshot [data-testid="stHorizontalBlock"] {
        display: grid !important;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.6rem;
        align-items: start;
    }
    .st-key-market_snapshot [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        width: 100% !important;
        min-width: 0 !important;
    }
    .st-key-market_snapshot [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child {
        grid-column: 1 / -1;
    }
    .st-key-market_snapshot [data-testid="stMetric"] {
        padding: 0.2rem 0 0.3rem;
    }
    .st-key-market_snapshot [data-testid="stMetricValue"] {
        font-size: clamp(1rem, 4.1vw, 1.35rem);
    }
    .st-key-market_snapshot [data-testid="stMetricLabel"] p {
        font-size: 0.75rem;
        line-height: 1.2;
    }
    .st-key-market_snapshot [data-testid="stColumn"]:first-child
    [data-testid="stMetricValue"] { font-size: 3.2rem; }
    [data-testid="stMetricValue"] { font-size: 1.65rem; }
    [role="tab"] {
        padding: 0.7rem 0.8rem;
    }
    [data-testid="stForm"] { padding: 0.8rem; }
}

@media (prefers-reduced-motion: reduce) {
    [data-testid="stButton"] button,
    [data-testid="stFormSubmitButton"] button,
    [data-testid="stDownloadButton"] button {
        transition: none;
    }
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# LSTM MODEL ARCHITECTURE
# ==========================================

class AdvancedLSTM(nn.Module):

    def __init__(self):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=64,
            num_layers=2,
            dropout=0.2,
            batch_first=True
        )

        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        return self.fc(output[:, -1, :])


# ==========================================
# STOCK MARKET OPTIONS
# ==========================================

markets = {

    "International Market": {

        "Apple": "AAPL",
        "Microsoft": "MSFT",
        "Google": "GOOGL",
        "Tesla": "TSLA",
        "Amazon": "AMZN",
        "NVIDIA": "NVDA"

    },

    "Indian Market": {

        "Reliance Industries": "RELIANCE.NS",
        "TCS": "TCS.NS",
        "Infosys": "INFY.NS",
        "State Bank of India": "SBIN.NS",
        "HDFC Bank": "HDFCBANK.NS",
        "ICICI Bank": "ICICIBANK.NS"

    }
}


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("StockPredict AI")

st.sidebar.caption(
    "Version 6.0 · Market research"
)

st.sidebar.divider()
st.sidebar.subheader("Market filters")

market = st.sidebar.selectbox(
    "Select Market",
    list(markets.keys())
)

company = st.sidebar.selectbox(
    "Select Company",
    list(markets[market].keys())
)

ticker = markets[market][company]

currency = "₹" if ticker.endswith(".NS") else "$"

period = st.sidebar.selectbox(
    "Time Period",
    ["3mo", "6mo", "1y", "2y", "5y"],
    index=2
)

chart_type = st.sidebar.radio(
    "Chart Type",
    ["Candlestick", "Line Chart"]
)

show_sma = st.sidebar.checkbox(
    "Show SMA 20",
    True
)

show_ema = st.sidebar.checkbox(
    "Show EMA 50",
    True
)

if st.sidebar.button("Refresh Market Data"):

    st.cache_data.clear()

    for key in list(st.session_state.keys()):

        if key.startswith("result_"):

            del st.session_state[key]

    st.rerun()

st.sidebar.divider()

st.sidebar.caption(
    "Powered by PyTorch LSTM, FinBERT, "
    "VADER and Financial Analytics."
)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def show_chart(fig, *, key=None):
    """Apply a consistent light chart theme without changing the underlying data."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Helvetica Neue, Arial, sans-serif", color="#171717", size=13),
        colorway=["#171717", "#e30613", "#737373", "#a3a3a3", "#595959", "#b45353"],
        title_font=dict(size=19, color="#171717"),
        margin=dict(l=12, r=16, t=52 if fig.layout.title.text else 20, b=68),
        legend=dict(orientation="h", x=0, y=-0.18, xanchor="left", yanchor="top"),
        hoverlabel=dict(bgcolor="#171717", font_color="#ffffff", bordercolor="#171717"),
        autosize=True,
    )

    fig.update_xaxes(
        gridcolor="#ededeb", linecolor="#171717", showline=True,
        zerolinecolor="#d1d1ce", automargin=True,
    )
    fig.update_yaxes(
        gridcolor="#ededeb", linecolor="#171717", showline=True,
        zerolinecolor="#d1d1ce", automargin=True,
    )
    fig.update_traces(
        increasing_line_color="#18764a", decreasing_line_color="#c90814",
        selector=dict(type="candlestick"),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None,
        key=key,
    )


def download_csv(label, dataframe, filename):

    st.download_button(
        label,
        dataframe.to_csv(
            index=False
        ).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=filename
    )


def save_result(name, signature, value):

    st.session_state[f"result_{name}"] = {
        "signature": signature,
        "value": value
    }


def read_result(name, signature):

    result = st.session_state.get(
        f"result_{name}"
    )

    if result and result["signature"] == signature:

        return result["value"]

    return None


# ==========================================
# STOCK DATA DOWNLOAD
# ==========================================

@st.cache_data(ttl=900)
def get_data(ticker, period):

    data = yf.download(
        ticker,
        period=period,
        auto_adjust=True,
        progress=False,
        threads=False,
        timeout=30
    )

    if data.empty:

        data = yf.Ticker(ticker).history(
            period=period,
            auto_adjust=True,
            timeout=30
        )

    if data.empty:

        raise ValueError(
            f"No stock data available for {ticker}"
        )

    if isinstance(data.columns, pd.MultiIndex):

        data.columns = (
            data.columns.get_level_values(0)
        )

    data.index = pd.to_datetime(data.index)

    if data.index.tz is not None:

        data.index = data.index.tz_localize(None)

    return data.dropna(
        subset=[
            "Open",
            "High",
            "Low",
            "Close",
            "Volume"
        ]
    ).sort_index()


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model(ticker):

    model_path = os.path.join(
        MODEL_DIR,
        f"{ticker}_model.pth"
    )

    scaler_path = os.path.join(
        MODEL_DIR,
        f"{ticker}_scaler.pkl"
    )

    model = AdvancedLSTM()

    model.load_state_dict(
        torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    scaler = joblib.load(scaler_path)

    return model, scaler


def load_metrics(ticker):

    path = os.path.join(
        MODEL_DIR,
        f"{ticker}_metrics.json"
    )

    with open(path, "r") as file:

        return json.load(file)


def model_available(ticker):

    suffixes = [
        "_model.pth",
        "_scaler.pkl",
        "_metrics.json",
        "_results.csv"
    ]

    return all(

        os.path.exists(
            os.path.join(
                MODEL_DIR,
                ticker + suffix
            )
        )

        for suffix in suffixes
    )


# ==========================================
# NEXT SESSION AI PREDICTION
# ==========================================

def predict_stock(ticker):

    model, scaler = load_model(ticker)

    recent = get_data(ticker, "1y")

    close = recent["Close"]

    returns = np.log(
        close / close.shift(1)
    ).dropna()

    if len(returns) < 60:

        raise ValueError(
            "Insufficient historical data."
        )

    sequence = returns.tail(60).to_numpy()

    scaled = scaler.transform(
        sequence.reshape(-1, 1)
    )

    inputs = torch.tensor(
        scaled.reshape(1, 60, 1),
        dtype=torch.float32
    )

    with torch.no_grad():

        output = model(inputs).numpy()

    predicted_return = float(
        scaler.inverse_transform(output)[0, 0]
    )

    current_price = float(close.iloc[-1])

    predicted_price = (
        current_price * np.exp(predicted_return)
    )

    change = (
        predicted_price / current_price - 1
    ) * 100

    return (
        current_price,
        float(predicted_price),
        float(change)
    )


# ==========================================
# MAIN DASHBOARD
# ==========================================

st.title("StockPredict AI")

st.caption(
    "Stock research, AI forecasts and portfolio analytics"
)

st.subheader(f"{company} / {ticker}")

try:

    data = get_data(ticker, period).copy()

except Exception as e:

    st.error(f"Market data error: {e}")

    st.stop()

if len(data) < 2:

    st.error("Insufficient market data.")

    st.stop()

latest = float(data["Close"].iloc[-1])

previous = float(data["Close"].iloc[-2])

daily_change = (
    latest / previous - 1
) * 100

data["SMA20"] = (
    data["Close"].rolling(20).mean()
)

data["EMA50"] = (
    data["Close"].ewm(
        span=50,
        adjust=False
    ).mean()
)

with st.container(key="market_snapshot"):
    a, b, c, d = st.columns([2, 1, 1, 1], vertical_alignment="bottom")

    a.metric(
        "Latest Closing Price",
        f"{currency}{latest:,.2f}",
        f"{daily_change:.2f}%"
    )

    b.metric(
        "Period High",
        f"{currency}{data['High'].max():,.2f}"
    )

    c.metric(
        "Period Low",
        f"{currency}{data['Low'].min():,.2f}"
    )

    d.metric(
        "Trading Volume",
        f"{data['Volume'].iloc[-1]:,.0f}"
    )

    st.caption(
        f"Latest available data: "
        f"{data.index[-1].date()} | "
        "Market data may be delayed."
    )

# ==========================================
# WEBSITE TABS
# ==========================================

tabs = st.tabs([

    "Market Overview",

    "AI Prediction",

    "Technical Analysis",

    "News Sentiment",

    "Model Performance",

    "Historical Data",

    "Future Forecast",

    "Stock Comparison",

    "Risk Analysis",

    "Portfolio Simulator",
    "Personal Watchlist",
    "Portfolio Holdings",
    "Stock Price Alerts",
    "Market Gainers & Losers",
    "PDF Report Downloads"

])


# ==========================================
# TAB 1: MARKET OVERVIEW
# ==========================================

with tabs[0]:

    st.subheader("Interactive Stock Price Chart")

    fig = go.Figure()

    if chart_type == "Candlestick":

        fig.add_trace(go.Candlestick(

            x=data.index,

            open=data["Open"],

            high=data["High"],

            low=data["Low"],

            close=data["Close"],

            name="Stock Price"

        ))

    else:

        fig.add_trace(go.Scatter(

            x=data.index,

            y=data["Close"],

            name="Closing Price",

            line=dict(
                color="#171717",
                width=2
            )

        ))

    if show_sma:

        fig.add_trace(go.Scatter(

            x=data.index,

            y=data["SMA20"],

            name="SMA 20",

            line=dict(color="#737373", dash="dash")

        ))

    if show_ema:

        fig.add_trace(go.Scatter(

            x=data.index,

            y=data["EMA50"],

            name="EMA 50",

            line=dict(color="#c90814", dash="dot")

        ))

    fig.update_layout(

        height=550,

        xaxis_rangeslider_visible=False,

        yaxis_title=f"Price ({currency})",

        hovermode="x unified"

    )

    show_chart(fig)

    st.subheader("Trading Volume")

    volume_fig = go.Figure()

    volume_fig.add_trace(go.Bar(

        x=data.index,

        y=data["Volume"],

        marker_color="#171717",

        name="Volume"

    ))

    volume_fig.update_layout(height=350)

    show_chart(volume_fig)


# ==========================================
# TAB 2: AI PREDICTION
# ==========================================

with tabs[1]:

    st.subheader("Next Trading Session Prediction")

    if model_available(ticker):

        if st.button("Generate AI Prediction", type="primary"):

            try:

                with st.spinner(
                    "Generating AI prediction..."
                ):

                    prediction = predict_stock(ticker)

                    save_result(
                        "prediction",
                        ticker,
                        prediction
                    )

            except Exception as e:

                st.error(f"Prediction failed: {e}")

        prediction = read_result(
            "prediction",
            ticker
        )

        if prediction is not None:

            current, predicted, change = prediction

            metrics = load_metrics(ticker)

            a, b, c = st.columns(3)

            a.metric(
                "Current Closing Price",
                f"{currency}{current:,.2f}"
            )

            b.metric(
                "LSTM Predicted Price",
                f"{currency}{predicted:,.2f}",
                f"{change:.2f}%"
            )

            c.metric(
                "Baseline Forecast",
                f"{currency}{current:,.2f}"
            )

            fig = go.Figure(go.Bar(

                x=[
                    "Current Price",
                    "LSTM Forecast",
                    "Baseline Forecast"
                ],

                y=[
                    current,
                    predicted,
                    current
                ],

                marker_color=[
                    "#737373",
                    "#171717",
                    "#c90814"
                ]

            ))

            fig.update_layout(

                title="Forecast Comparison",

                yaxis_title=f"Price ({currency})",

                height=450

            )

            show_chart(fig)

            improvement = metrics["improvement"]

            if improvement > 0:

                st.info(
                    f"LSTM achieved {improvement:.2f}% "
                    "lower historical RMSE than baseline. "
                    "Future superiority is not guaranteed."
                )

            else:

                st.warning(
                    "The baseline historically performed "
                    "better than the LSTM. Treat this "
                    "AI forecast as experimental."
                )

            st.caption(
                "Baseline assumes the next closing price "
                "equals the latest closing price."
            )

    else:

        st.warning(
            "A trained AI model is not available "
            "for this company yet."
        )

        st.info(
            "Supported AI models: Apple, Reliance, "
            "TCS, Infosys, SBI and HDFC Bank."
        )


# ==========================================
# TAB 3: TECHNICAL ANALYSIS
# ==========================================

with tabs[2]:

    st.subheader("Technical Analysis Dashboard")

    delta = data["Close"].diff()

    gain = delta.clip(lower=0).ewm(

        alpha=1/14,

        adjust=False,

        min_periods=14

    ).mean()

    loss = (-delta.clip(upper=0)).ewm(

        alpha=1/14,

        adjust=False,

        min_periods=14

    ).mean()

    rs = gain / loss

    data["RSI"] = 100 - (100 / (1 + rs))

    data.loc[
        (gain == 0) & (loss == 0),
        "RSI"
    ] = 50

    ema12 = data["Close"].ewm(
        span=12,
        adjust=False
    ).mean()

    ema26 = data["Close"].ewm(
        span=26,
        adjust=False
    ).mean()

    data["MACD"] = ema12 - ema26

    data["Signal"] = data["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    rsi = float(data["RSI"].iloc[-1])

    a, b, c, d = st.columns(4)

    a.metric(
        "RSI (14)",
        f"{rsi:.2f}"
    )

    b.metric(
        "MACD",
        f"{data['MACD'].iloc[-1]:.2f}"
    )

    c.metric(
        "SMA 20",
        f"{currency}{data['SMA20'].iloc[-1]:.2f}"
    )

    d.metric(
        "EMA 50",
        f"{currency}{data['EMA50'].iloc[-1]:.2f}"
    )

    if not np.isfinite(rsi):

        st.info("Insufficient data for RSI.")

    elif rsi > 70:

        st.warning(
            "RSI indicates an overbought condition."
        )

    elif rsi < 30:

        st.info(
            "RSI indicates an oversold condition."
        )

    else:

        st.info(
            "RSI is within the neutral range."
        )

    rsi_fig = go.Figure()

    rsi_fig.add_trace(go.Scatter(

        x=data.index,

        y=data["RSI"],

        name="RSI",

        line=dict(color="#c90814")

    ))

    rsi_fig.add_hline(

        y=70,

        line_color="red",

        line_dash="dash"

    )

    rsi_fig.add_hline(

        y=30,

        line_color="green",

        line_dash="dash"

    )

    rsi_fig.update_layout(

        title="Relative Strength Index",

        height=400

    )

    show_chart(rsi_fig)

    macd_fig = go.Figure()

    macd_fig.add_trace(go.Scatter(

        x=data.index,

        y=data["MACD"],

        name="MACD"

    ))

    macd_fig.add_trace(go.Scatter(

        x=data.index,

        y=data["Signal"],

        name="Signal Line"

    ))

    macd_fig.add_trace(go.Bar(

        x=data.index,

        y=data["MACD"] - data["Signal"],

        name="Histogram"

    ))

    macd_fig.update_layout(

        title="MACD Analysis",

        height=400

    )

    show_chart(macd_fig)


# ==========================================
# TAB 4: FINBERT AND VADER SENTIMENT
# ==========================================

with tabs[3]:

    st.subheader(
        "Advanced Financial News Sentiment"
    )

    engine = st.selectbox(

        "Select Sentiment Analysis Model",

        ["FinBERT", "VADER"]

    )

    if engine == "FinBERT":

        st.info(
            "FinBERT uses a pretrained financial "
            "BERT Transformer model."
        )

    else:

        st.info(
            "VADER uses rule-based NLP "
            "sentiment analysis."
        )

    news_signature = (ticker, engine)

    if st.button("Analyze Latest News", type="primary"):

        try:

            with st.spinner(
                f"Analyzing news using {engine}..."
            ):

                news = analyze_news(
                    ticker,
                    engine
                )

                save_result(
                    "news",
                    news_signature,
                    news
                )

        except Exception as e:

            st.error(
                f"Sentiment analysis failed: {e}"
            )

    news = read_result(
        "news",
        news_signature
    )

    if news is not None:

        if news.empty:

            st.warning(
                "No financial news available."
            )

        else:

            positive = int(
                (news["Sentiment"] == "Positive").sum()
            )

            negative = int(
                (news["Sentiment"] == "Negative").sum()
            )

            neutral = int(
                (news["Sentiment"] == "Neutral").sum()
            )

            average = float(
                news["Score"].mean()
            )

            a, b, c, d = st.columns(4)

            a.metric("Positive News", positive)

            b.metric("Negative News", negative)

            c.metric("Neutral News", neutral)

            if engine == "FinBERT":

                confidence = (
                    news["Confidence"].mean() * 100
                )

                d.metric(
                    "Average Confidence",
                    f"{confidence:.2f}%"
                )

            else:

                d.metric(
                    "Average Sentiment Score",
                    f"{average:.2f}"
                )

            sentiment_fig = go.Figure(go.Pie(

                labels=[
                    "Positive",
                    "Negative",
                    "Neutral"
                ],

                values=[
                    positive,
                    negative,
                    neutral
                ],

                hole=0.5,

                marker=dict(
                    colors=[
                        "#18764a",
                        "#c90814",
                        "#a3a3a3"
                    ]
                )

            ))

            sentiment_fig.update_layout(

                title=f"{engine} Sentiment Distribution",

                height=450

            )

            show_chart(sentiment_fig)

            st.subheader("Overall News Sentiment")

            if average >= 0.05:

                st.success(
                    "Positive overall headline sentiment"
                )

            elif average <= -0.05:

                st.warning(
                    "Negative overall headline sentiment"
                )

            else:

                st.info(
                    "Neutral overall headline sentiment"
                )

            st.subheader("Analyzed News Headlines")

            for _, row in news.iterrows():

                with st.container(border=True):

                    st.markdown(
                        f"**{row['Headline']}**"
                    )

                    st.caption(
                        f"Publisher: {row['Publisher']}"
                    )

                    if row["Sentiment"] == "Positive":

                        st.success("Positive Sentiment")

                    elif row["Sentiment"] == "Negative":

                        st.error("Negative Sentiment")

                    else:

                        st.info("Neutral Sentiment")

                    if engine == "FinBERT":

                        confidence = float(
                            row["Confidence"]
                        )

                        st.write(
                            f"Model Confidence: "
                            f"{confidence * 100:.2f}%"
                        )

                        st.progress(
                            min(
                                1.0,
                                max(0.0, confidence)
                            )
                        )

                    else:

                        st.write(
                            f"Sentiment Score: "
                            f"{row['Score']:.3f}"
                        )

                    link = str(row["Link"])

                    if link.startswith(
                        ("https://", "http://")
                    ):

                        st.link_button(
                            "Read Full Article",
                            link
                        )

            download_csv(

                "Download Sentiment Report",

                news,

                f"{ticker}_{engine}_sentiment.csv"

            )

            st.caption(
                "Sentiment confidence is not measured "
                "accuracy. News sentiment is not an "
                "input to the current LSTM models."
            )


# ==========================================
# TAB 5: MODEL PERFORMANCE
# ==========================================

with tabs[4]:

    st.subheader("Company-Specific Model Performance")

    if model_available(ticker):

        metrics = load_metrics(ticker)

        a, b, c = st.columns(3)

        a.metric(
            "LSTM RMSE",
            f"{metrics['lstm_rmse']:.4f}"
        )

        b.metric(
            "Baseline RMSE",
            f"{metrics['baseline_rmse']:.4f}"
        )

        c.metric(
            "Improvement",
            f"{metrics['improvement']:.2f}%"
        )

        results = pd.read_csv(

            os.path.join(
                MODEL_DIR,
                f"{ticker}_results.csv"
            )

        )

        results["Date"] = pd.to_datetime(
            results["Date"]
        )

        performance_fig = go.Figure()

        for column, label in [

            ("Actual_Price", "Actual Price"),

            ("Predicted_Price", "LSTM Prediction"),

            ("Baseline_Price", "Baseline Prediction")

        ]:

            performance_fig.add_trace(go.Scatter(

                x=results["Date"],

                y=results[column],

                name=label

            ))

        performance_fig.update_layout(

            title="Actual vs Predicted Prices",

            height=500

        )

        show_chart(performance_fig)

        st.write(
            "Dataset available through:",
            metrics["data_end"]
        )

        st.write(
            "Sequence Length:",
            metrics["sequence_length"],
            "trading sessions"
        )

        download_csv(

            "Download Model Results",

            results,

            f"{ticker}_model_results.csv"

        )

    else:

        st.info(
            "No trained model available for this stock."
        )

    st.subheader("All Trained Model Performance")

    all_metrics = []

    if os.path.isdir(MODEL_DIR):

        for filename in os.listdir(MODEL_DIR):

            if filename.endswith("_metrics.json"):

                with open(

                    os.path.join(
                        MODEL_DIR,
                        filename
                    )

                ) as file:

                    item = json.load(file)

                all_metrics.append({

                    "Stock": item["ticker"],

                    "LSTM RMSE": item["lstm_rmse"],

                    "Baseline RMSE": item["baseline_rmse"],

                    "Improvement (%)": item["improvement"]

                })

    if all_metrics:

        comparison = pd.DataFrame(all_metrics)

        st.dataframe(

            comparison.round(4),

            use_container_width=True,

            hide_index=True

        )

        comparison_fig = px.bar(

            comparison,

            x="Stock",

            y="Improvement (%)",

            color="Improvement (%)",

            color_continuous_scale=[
                "#c90814",
                "#a3a3a3",
                "#18764a"
            ],

            color_continuous_midpoint=0,

            title="Multi-Company Model Comparison"

        )

        show_chart(comparison_fig)

        st.caption(
            "Positive improvement means lower RMSE "
            "than baseline. Negative improvement "
            "means higher RMSE."
        )


# ==========================================
# TAB 6: HISTORICAL DATA
# ==========================================

with tabs[5]:

    st.subheader("Historical Stock Market Data")

    st.dataframe(

        data.sort_index(ascending=False),

        use_container_width=True

    )

    historical_export = data.reset_index()

    download_csv(

        "Download Historical Data",

        historical_export,

        f"{ticker}_historical_data.csv"

    )


# ==========================================
# TAB 7: FUTURE FORECAST
# ==========================================

with tabs[6]:

    st.subheader("Future Stock Price Forecast")

    st.caption(
        "Multi-session forecasting using Recursive LSTM."
    )

    if model_available(ticker):

        duration = st.selectbox(

            "Select Forecast Duration",

            [1, 7, 15, 30],

            index=1,

            format_func=lambda x: (
                f"{x} Trading Sessions"
            )

        )

        forecast_signature = (
            ticker,
            duration
        )

        if st.button("Generate Future Forecast", type="primary"):

            try:

                with st.spinner(
                    "Generating future forecasts..."
                ):

                    result = generate_forecast(
                        ticker,
                        duration
                    )

                    save_result(

                        "forecast",

                        forecast_signature,

                        result

                    )

            except Exception as e:

                st.error(f"Forecast failed: {e}")

        saved = read_result(

            "forecast",

            forecast_signature

        )

        if saved is not None:

            history, forecast = saved

            current_price = float(
                history.iloc[-1]
            )

            final_price = float(
                forecast["Predicted_Price"].iloc[-1]
            )

            expected_return = (

                final_price / current_price - 1

            ) * 100

            a, b, c, d = st.columns(4)

            a.metric(

                "Current Price",

                f"{currency}{current_price:,.2f}"

            )

            b.metric(

                "Forecasted Price",

                f"{currency}{final_price:,.2f}"

            )

            c.metric(

                "Projected Return",

                f"{expected_return:.2f}%"

            )

            d.metric(

                "Forecast Duration",

                f"{duration} Sessions"

            )

            recent_history = history.tail(90)

            forecast_fig = go.Figure()

            forecast_fig.add_trace(go.Scatter(

                x=recent_history.index,

                y=recent_history.values,

                name="Historical Price",

                line=dict(
                    color="#171717",
                    width=2
                )

            ))

            future_x = [

                history.index[-1]

            ] + list(forecast["Date"])

            future_y = [

                current_price

            ] + list(forecast["Predicted_Price"])

            forecast_fig.add_trace(go.Scatter(

                x=future_x,

                y=future_y,

                name="LSTM Forecast",

                mode="lines+markers",

                line=dict(

                    color="#18764a",

                    width=3,

                    dash="dash"

                )

            ))

            forecast_fig.add_trace(go.Scatter(

                x=future_x,

                y=[current_price] * len(future_x),

                name="Baseline Forecast",

                line=dict(

                    color="#c90814",

                    dash="dot"

                )

            ))

            forecast_fig.update_layout(

                title=f"{company} Future Forecast",

                height=550,

                yaxis_title=f"Price ({currency})",

                hovermode="x unified"

            )

            show_chart(forecast_fig)

            st.subheader("Session-by-Session Forecast")

            st.dataframe(

                forecast.round(2),

                use_container_width=True,

                hide_index=True

            )

            download_csv(

                "Download Forecast Report",

                forecast,

                f"{ticker}_{duration}_forecast.csv"

            )

            st.warning(
                "Multi-session forecasts are experimental. "
                "Errors can accumulate. Dates follow the scheduled "
                "exchange calendar and may change if sessions are rescheduled."
            )

        st.divider()

        st.subheader(
            "Historical Forecast Evaluation"
        )

        if st.button("Evaluate Forecast Performance", type="primary"):

            try:

                with st.spinner(
                    "Running historical evaluation..."
                ):

                    result = evaluate_forecast(

                        ticker,

                        duration

                    )

                    save_result(

                        "evaluation",

                        forecast_signature,

                        result

                    )

            except Exception as e:

                st.error(f"Evaluation failed: {e}")

        evaluation = read_result(

            "evaluation",

            forecast_signature

        )

        if evaluation is not None:

            results, metrics = evaluation

            a, b, c, d = st.columns(4)

            a.metric(

                "LSTM RMSE",

                f"{metrics['lstm_rmse']:.4f}"

            )

            b.metric(

                "Baseline RMSE",

                f"{metrics['baseline_rmse']:.4f}"

            )

            c.metric(

                "MAE",

                f"{metrics['mae']:.4f}"

            )

            d.metric(

                "Improvement",

                f"{metrics['improvement']:.2f}%"

            )

            st.write(

                "Historical forecast samples:",

                metrics["samples"]

            )

            evaluation_fig = go.Figure()

            for column, label in [

                ("Actual_Price", "Actual Price"),

                ("Predicted_Price", "LSTM Forecast"),

                ("Baseline_Price", "Baseline Forecast")

            ]:

                evaluation_fig.add_trace(go.Scatter(

                    x=results["Forecast_Date"],

                    y=results[column],

                    name=label

                ))

            evaluation_fig.update_layout(

                title="Historical Forecast Evaluation",

                height=500

            )

            show_chart(evaluation_fig)

            if metrics["improvement"] > 0:

                st.info(
                    "LSTM achieved lower historical "
                    "RMSE than baseline."
                )

            else:

                st.warning(
                    "LSTM did not outperform the "
                    "baseline for this duration."
                )

            download_csv(

                "Download Backtesting Results",

                results,

                f"{ticker}_{duration}_backtest.csv"

            )

            st.caption(
                f"Forecast origins: {metrics['first_origin']} to {metrics['last_origin']}. "
                f"{metrics['post_dataset_samples']} originated on or after the saved dataset end. "
                "This held-out diagnostic may overlap the saved test set and is not "
                "a fully independent prospective evaluation."
            )

    else:

        st.warning(
            "No trained LSTM model available."
        )


# ==========================================
# ANALYTICS STOCK OPTIONS
# ==========================================

analytics_stocks = markets[market]

stock_names = list(
    analytics_stocks.keys()
)

if market == "Indian Market":

    default_stocks = [

        "Reliance Industries",

        "TCS",

        "State Bank of India"

    ]

else:

    default_stocks = stock_names[:3]


# ==========================================
# TAB 8: STOCK COMPARISON
# ==========================================

with tabs[7]:

    st.subheader("Multi-Stock Comparison Dashboard")

    st.caption(
        "Compare normalized stock performance "
        "and return correlations."
    )

    selected = st.multiselect(

        "Select Companies",

        stock_names,

        default=default_stocks,

        key=f"comparison_stocks_{market}"

    )

    comparison_period = st.selectbox(

        "Comparison Period",

        ["3mo", "6mo", "1y", "2y", "5y"],

        index=2,

        key="comparison_period"

    )

    selected_tickers = [

        analytics_stocks[name]

        for name in selected

    ]

    comparison_signature = (

        tuple(selected_tickers),

        comparison_period

    )

    if st.button("Compare Stocks", type="primary"):

        if len(selected) < 2:

            st.warning(
                "Select at least two companies."
            )

        else:

            try:

                with st.spinner(
                    "Comparing selected stocks..."
                ):

                    result = compare_stocks(

                        selected_tickers,

                        comparison_period

                    )

                    save_result(

                        "comparison",

                        comparison_signature,

                        result

                    )

            except Exception as e:

                st.error(f"Comparison failed: {e}")

    saved_comparison = read_result(

        "comparison",

        comparison_signature

    )

    if saved_comparison is not None:

        prices, normalized, correlation, summary = (
            saved_comparison
        )

        st.subheader("Normalized Stock Performance")

        fig = go.Figure()

        for stock in normalized.columns:

            fig.add_trace(go.Scatter(

                x=normalized.index,

                y=normalized[stock],

                name=stock,

                mode="lines"

            ))

        fig.update_layout(

            height=500,

            yaxis_title="Normalized Price (Base 100)",

            hovermode="x unified"

        )

        show_chart(fig)

        st.caption(
            "All stocks start at 100 to compare "
            "relative historical performance."
        )

        st.subheader("Stock Correlation Heatmap")

        heatmap = go.Figure(go.Heatmap(

            z=correlation.values,

            x=correlation.columns,

            y=correlation.index,

            colorscale="RdBu",

            zmin=-1,

            zmax=1,

            text=correlation.round(2).values,

            texttemplate="%{text}"

        ))

        heatmap.update_layout(height=450)

        show_chart(heatmap)

        st.subheader("Stock Performance Summary")

        st.dataframe(

            summary.round(2),

            use_container_width=True,

            hide_index=True

        )

        return_fig = px.bar(

            summary,

            x="Stock",

            y="Total Return (%)",

            color="Total Return (%)",

            color_continuous_scale=[
                "#c90814",
                "#a3a3a3",
                "#18764a"
            ],

            color_continuous_midpoint=0,

            title="Historical Return Comparison"

        )

        show_chart(return_fig)

        download_csv(

            "Download Comparison Report",

            summary,

            "stock_comparison.csv"

        )

        st.caption(
            f"Common data period: "
            f"{prices.index[0].date()} to "
            f"{prices.index[-1].date()}."
        )


# ==========================================
# TAB 9: RISK ANALYSIS
# ==========================================

with tabs[8]:

    st.subheader("Advanced Stock Risk Analysis")

    st.caption(
        "Historical volatility, downside risk "
        "and risk-adjusted performance."
    )

    risk_period = st.selectbox(

        "Risk Analysis Period",

        ["3mo", "6mo", "1y", "2y", "5y"],

        index=2,

        key="risk_period"

    )

    risk_free = st.number_input(

        "Annual Risk-Free Rate (%)",

        min_value=0.0,

        max_value=20.0,

        value=0.0,

        step=0.25

    )

    risk_signature = (

        ticker,

        risk_period,

        risk_free

    )

    if st.button("Analyze Stock Risk", type="primary"):

        try:

            with st.spinner(
                "Calculating financial risk..."
            ):

                risk_prices = get_comparison_data(

                    [ticker],

                    risk_period

                )

                close = risk_prices[ticker]

                metrics = calculate_risk(

                    close,

                    risk_free / 100

                )

                save_result(

                    "risk",

                    risk_signature,

                    (close, metrics)

                )

        except Exception as e:

            st.error(f"Risk analysis failed: {e}")

    saved_risk = read_result(

        "risk",

        risk_signature

    )

    if saved_risk is not None:

        close, metrics = saved_risk

        a, b, c, d = st.columns(4)

        a.metric(

            "Total Return",

            f"{metrics['Total Return (%)']:.2f}%"

        )

        b.metric(

            "Annualized Volatility",

            f"{metrics['Annualized Volatility (%)']:.2f}%"

        )

        c.metric(

            "Sharpe Ratio",

            f"{metrics['Sharpe Ratio']:.2f}"

        )

        d.metric(

            "Maximum Drawdown",

            f"{metrics['Maximum Drawdown (%)']:.2f}%"

        )

        a, b, c = st.columns(3)

        a.metric(

            "Annualized Return",

            f"{metrics['Annualized Return (%)']:.2f}%"

        )

        b.metric(

            "Daily VaR 95%",

            f"{metrics['Daily VaR 95% (%)']:.2f}%"

        )

        c.metric(

            "Daily CVaR 95%",

            f"{metrics['Daily CVaR 95% (%)']:.2f}%"

        )

        drawdown = (

            close / close.cummax() - 1

        ) * 100

        st.subheader("Historical Drawdown")

        drawdown_fig = go.Figure(go.Scatter(

            x=drawdown.index,

            y=drawdown.values,

            fill="tozeroy",

            name="Drawdown",

            line=dict(color="#c90814")

        ))

        drawdown_fig.update_layout(

            height=400,

            yaxis_title="Drawdown (%)"

        )

        show_chart(drawdown_fig)

        daily_returns = (

            close.pct_change(
                fill_method=None
            ).dropna() * 100

        )

        st.subheader("Daily Return Distribution")

        distribution = go.Figure(go.Histogram(

            x=daily_returns,

            nbinsx=50,

            marker_color="#171717"

        ))

        distribution.update_layout(

            height=400,

            xaxis_title="Daily Return (%)",

            yaxis_title="Frequency"

        )

        show_chart(distribution)

        st.subheader("Risk Metrics Explanation")

        st.write(
            "**Volatility:** Historical price fluctuation."
        )

        st.write(
            "**Sharpe Ratio:** Excess return relative "
            "to volatility."
        )

        st.write(
            "**Maximum Drawdown:** Largest historical "
            "peak-to-trough decline."
        )

        st.write(
            "**VaR:** Historical 5th-percentile daily "
            "return threshold."
        )

        st.write(
            "**CVaR:** Average return in the historical "
            "lower tail."
        )

        risk_table = pd.DataFrame(

            list(metrics.items()),

            columns=["Metric", "Value"]

        )

        download_csv(

            "Download Risk Analysis Report",

            risk_table,

            f"{ticker}_risk_report.csv"

        )

        st.caption(
            "Historical risk estimates do not guarantee "
            "future performance or maximum possible losses."
        )


# ==========================================
# TAB 10: PORTFOLIO TRACKER
# ==========================================

with tabs[9]:

    st.subheader("Portfolio Performance Simulator")

    st.caption(
        "Simulate historical buy-and-hold investments."
    )

    portfolio_stocks = st.multiselect(

        "Select Portfolio Companies",

        stock_names,

        default=default_stocks,

        key=f"portfolio_stocks_{market}"

    )

    investment = st.number_input(

        f"Initial Investment ({currency})",

        min_value=100.0,

        value=100000.0,

        step=1000.0,

        key=f"portfolio_amount_{market}"

    )

    portfolio_period = st.selectbox(

        "Investment Period",

        ["3mo", "6mo", "1y", "2y", "5y"],

        index=2,

        key="portfolio_period"

    )

    weights = []

    if portfolio_stocks:

        st.subheader("Investment Allocation")

        allocation_method = st.radio(

            "Allocation Method",

            ["Equal Allocation", "Custom Allocation"],

            horizontal=True

        )

        if allocation_method == "Equal Allocation":

            weights = [

                100 / len(portfolio_stocks)

            ] * len(portfolio_stocks)

            for name, weight in zip(

                portfolio_stocks,

                weights

            ):

                st.write(
                    f"{name}: {weight:.2f}%"
                )

        else:

            for name in portfolio_stocks:

                weight = st.number_input(

                    f"{name} Weight (%)",

                    min_value=0.0,

                    max_value=100.0,

                    value=round(

                        100 / len(portfolio_stocks),

                        2

                    ),

                    key=f"weight_{market}_{name}"

                )

                weights.append(weight)

        st.write(
            f"Total Allocation: {sum(weights):.2f}%"
        )

    portfolio_tickers = [

        analytics_stocks[name]

        for name in portfolio_stocks

    ]

    portfolio_signature = (

        tuple(portfolio_tickers),

        tuple(weights),

        investment,

        portfolio_period

    )

    if st.button("Analyze Portfolio", type="primary"):

        if not portfolio_stocks:

            st.warning(
                "Select at least one company."
            )

        elif abs(sum(weights) - 100) > 0.05:

            st.warning(
                "Portfolio weights must total 100%."
            )

        else:

            try:

                with st.spinner(
                    "Analyzing portfolio performance..."
                ):

                    result = calculate_portfolio(

                        portfolio_tickers,

                        weights,

                        investment,

                        portfolio_period

                    )

                    save_result(

                        "portfolio",

                        portfolio_signature,

                        result

                    )

            except Exception as e:

                st.error(
                    f"Portfolio analysis failed: {e}"
                )

    saved_portfolio = read_result(

        "portfolio",

        portfolio_signature

    )

    if saved_portfolio is not None:

        results, allocation, summary, risk = (
            saved_portfolio
        )

        a, b, c, d = st.columns(4)

        a.metric(

            "Initial Investment",

            f"{currency}{summary['Initial Investment']:,.2f}"

        )

        b.metric(

            "Final Portfolio Value",

            f"{currency}{summary['Final Portfolio Value']:,.2f}"

        )

        c.metric(

            "Profit / Loss",

            f"{currency}{summary['Profit/Loss']:,.2f}"

        )

        d.metric(

            "Total Return",

            f"{summary['Total Return (%)']:.2f}%"

        )

        st.subheader("Portfolio Growth")

        portfolio_fig = go.Figure()

        portfolio_fig.add_trace(go.Scatter(

            x=results.index,

            y=results["Portfolio_Value"],

            name="Portfolio Value",

            line=dict(

                color="#18764a",

                width=3

            )

        ))

        portfolio_fig.add_trace(go.Scatter(

            x=results.index,

            y=results["Initial_Investment"],

            name="Initial Investment",

            line=dict(

                color="#c90814",

                dash="dash"

            )

        ))

        portfolio_fig.update_layout(

            height=500,

            yaxis_title=f"Value ({currency})",

            hovermode="x unified"

        )

        show_chart(portfolio_fig)

        st.subheader("Portfolio Allocation")

        allocation_fig = go.Figure(go.Pie(

            labels=allocation["Stock"],

            values=allocation["Allocated_Amount"],

            hole=0.5

        ))

        allocation_fig.update_layout(height=400)

        show_chart(allocation_fig)

        st.dataframe(

            allocation.round(2),

            use_container_width=True,

            hide_index=True

        )

        st.subheader("Portfolio Risk Metrics")

        a, b, c = st.columns(3)

        a.metric(

            "Annualized Volatility",

            f"{risk['Annualized Volatility (%)']:.2f}%"

        )

        b.metric(

            "Sharpe Ratio",

            f"{risk['Sharpe Ratio']:.2f}"

        )

        c.metric(

            "Maximum Drawdown",

            f"{risk['Maximum Drawdown (%)']:.2f}%"

        )

        download_csv(

            "Download Portfolio Allocation Report",

            allocation,

            "portfolio_allocation.csv"

        )

        download_csv(

            "Download Portfolio Historical Report",

            results.reset_index(),

            "portfolio_history.csv"

        )

        st.caption(
            "Historical simulation using adjusted prices. "
            "Taxes and transaction charges are excluded. "
            "Portfolio Sharpe ratio assumes a zero "
            "risk-free rate."
        )

    # ======================================
    # INVESTMENT CALCULATOR
    # ======================================

    st.divider()

    st.subheader("Historical Investment Calculator")

    st.caption(
        f"Calculate historical investment returns "
        f"for {company}."
    )

    calculator_amount = st.number_input(

        f"Investment Amount ({currency})",

        min_value=100.0,

        value=10000.0,

        step=1000.0,

        key=f"calculator_amount_{market}"

    )

    calculator_period = st.selectbox(

        "Historical Investment Duration",

        ["3mo", "6mo", "1y", "2y", "5y"],

        index=2,

        key="calculator_period"

    )

    calculator_signature = (

        ticker,

        calculator_amount,

        calculator_period

    )

    if st.button("Calculate Investment Returns", type="primary"):

        try:

            result = calculate_investment(

                ticker,

                calculator_amount,

                calculator_period

            )

            save_result(

                "calculator",

                calculator_signature,

                result

            )

        except Exception as e:

            st.error(f"Calculation failed: {e}")

    result = read_result(

        "calculator",

        calculator_signature

    )

    if result is not None:

        a, b, c = st.columns(3)

        a.metric(

            "Final Investment Value",

            f"{currency}{result['Final Investment Value']:,.2f}"

        )

        b.metric(

            "Profit / Loss",

            f"{currency}{result['Profit/Loss']:,.2f}"

        )

        c.metric(

            "Historical Return",

            f"{result['Return (%)']:.2f}%"

        )

        st.caption(
            "Historical adjusted-price simulation, "
            "not a future investment prediction."
        )


# ==========================================
# VERSION 6: PERSONAL DASHBOARD
# ==========================================

def v6_money(value, unit):
    return 'N/A' if pd.isna(value) else f'{unit} {value:,.2f}'


def v6_table(frame):
    st.dataframe(frame, use_container_width=True, hide_index=True)


def v6_action(function, *args):
    try:
        result = function(*args)
        st.session_state.pop('result_v6_pdf', None)
        st.session_state['v6_notice'] = 'Saved successfully.' if result is not False else 'No change was needed.'
        st.rerun()
    except Exception as exc:
        st.error(str(exc))


if 'v6_notice' in st.session_state:
    st.success(st.session_state.pop('v6_notice'))

with tabs[10]:
    st.subheader('Personal Watchlist')
    st.caption(
        ("Saved locally in SQLite." if STORAGE_MODE == "local"
         else "Saved in this browser session; closing the session may discard data.")
        + " Prices are latest available daily quotes."
    )
    if st.button(f'Add {company} to watchlist', key='v6_watch_add'):
        v6_action(add_to_watchlist, ticker, company, market)
    saved_watch = get_watchlist()
    if saved_watch.empty:
        st.info('Your watchlist is empty.')
    else:
        watch = get_watchlist_overview()
        changes = pd.to_numeric(watch['Change (%)'], errors='coerce')
        a,b,c,d = st.columns(4)
        a.metric('Saved stocks', len(watch))
        b.metric('Gainers', int((changes > 0).sum()))
        c.metric('Losers', int((changes < 0).sum()))
        d.metric('Unavailable', int(changes.isna().sum()))
        v6_table(watch)
        download_csv('Download Watchlist CSV', watch, 'personal_watchlist.csv')
        remove_ticker = st.selectbox('Remove saved stock', saved_watch['ticker'].tolist(), key='v6_watch_remove_select')
        if st.button('Remove from watchlist', key='v6_watch_remove'):
            v6_action(remove_from_watchlist, remove_ticker)

with tabs[11]:
    st.subheader('Actual Portfolio Tracker')
    st.caption('Manually recorded holdings, not connected to a brokerage. INR and USD are kept separate.')
    with st.form('v6_add_holding'):
        st.write(f'Add holding: {company} ({ticker})')
        qty = st.number_input('Quantity', min_value=0.0001, value=1.0, format='%.4f')
        cost = st.number_input(f'Purchase price ({currency})', min_value=0.01, value=100.0)
        bought = st.date_input('Purchase date', value=date.today(), max_value=date.today())
        if st.form_submit_button('Save holding', type="primary"):
            v6_action(add_holding, ticker, company, market, qty, cost, bought)
    holdings = get_portfolio_overview()
    if holdings.empty:
        st.info('No holdings saved.')
    else:
        summary = get_portfolio_summary()
        for _, item in summary.iterrows():
            unit = item['Currency']
            st.markdown(f'**{unit} portfolio**')
            a,b,c,d = st.columns(4)
            a.metric('Total invested', v6_money(item['Total Invested'], unit))
            b.metric('Valued holdings', v6_money(item['Current Value'], unit))
            c.metric('Unrealized P/L', v6_money(item['Profit/Loss'], unit))
            d.metric('Return', 'N/A' if pd.isna(item['Return (%)']) else f"{item['Return (%)']:.2f}%")
            if item['Unavailable Holdings']:
                st.warning('Some quotes are unavailable; value and return cover priced holdings only.')
        v6_table(holdings)
        allocation = get_portfolio_allocation()
        if not allocation.empty:
            for unit, group in allocation.groupby('Currency'):
                fig = px.pie(group, names='Company', values='Current Value', title=f'{unit} allocation', hole=0.45)
                show_chart(fig, key=f'v6_allocation_{unit}')
        download_csv('Download Actual Holdings CSV', holdings, 'actual_holdings.csv')
        ids = holdings['Holding ID'].tolist()
        chosen = st.selectbox('Manage holding ID', ids, key='v6_holding_select')
        selected_holding = holdings.loc[holdings['Holding ID'] == chosen].iloc[0]
        with st.form(f'v6_edit_holding_{chosen}'):
            new_qty = st.number_input('Updated quantity', min_value=0.0001, value=float(selected_holding['Quantity']), format='%.4f')
            new_cost = st.number_input('Updated purchase price', min_value=0.01, value=float(selected_holding['Purchase Price']))
            if st.form_submit_button('Update holding'):
                v6_action(update_holding, chosen, new_qty, new_cost)
        if st.button('Remove selected holding', key='v6_holding_remove'):
            v6_action(remove_holding, chosen)
    st.caption('Returns exclude fees, taxes, dividends and corporate-action adjustments.')

with tabs[12]:
    st.subheader('Stock Price Alerts')
    st.caption('Checks latest available daily quotes when you press Check alerts. No background notifications.')
    with st.form('v6_alert_form'):
        st.write(f'Create alert for {company} ({ticker})')
        target = st.number_input(f'Target price ({currency})', min_value=0.01, value=100.0)
        condition = st.radio('Trigger condition (inclusive)', ['Above', 'Below'], horizontal=True)
        if st.form_submit_button('Save price alert', type="primary"):
            v6_action(add_price_alert, ticker, company, target, condition)
    if st.button('Check alerts', key='v6_check_alerts'):
        try:
            get_stock_quote.clear()
            triggered = monitor_price_alerts()
            if triggered.empty:
                st.info('No new alerts triggered. Unavailable quotes are skipped.')
            else:
                st.success(f'{len(triggered)} alert(s) triggered.')
                v6_table(triggered)
        except Exception as exc:
            st.error(f'Alert check failed: {exc}')
    alert_summary = get_alert_summary()
    for col, (label, count) in zip(st.columns(3), alert_summary.items()):
        col.metric(label, count)
    alerts = get_alert_overview()
    if alerts.empty:
        st.info('No saved alerts.')
    else:
        v6_table(alerts)
        download_csv('Download Alerts CSV', alerts, 'personal_alerts.csv')
        alert_id = st.selectbox('Manage alert ID', alerts['Alert ID'].tolist(), key='v6_alert_select')
        a,b = st.columns(2)
        if a.button('Reset alert', key='v6_alert_reset'):
            v6_action(reset_price_alert, alert_id)
        if b.button('Remove alert', key='v6_alert_remove'):
            v6_action(remove_price_alert, alert_id)

with tabs[13]:
    st.subheader('Market Gainers and Losers')
    st.caption('Selected six companies per market, not a broad market index.')
    market_choice = st.selectbox('Market to scan', list(markets), key='v6_market_choice')
    if st.button('Scan market', key='v6_scan_market'):
        try:
            with st.spinner('Fetching stock quotes...'):
                overview = get_market_overview(market_choice)
                save_result('v6_market', market_choice, overview)
        except Exception as exc:
            st.error(f'Market scan failed: {exc}')
    overview = read_result('v6_market', market_choice)
    if overview is not None:
        changes = pd.to_numeric(overview['Change (%)'], errors='coerce')
        gainers = overview.loc[changes > 0].sort_values('Change (%)', ascending=False)
        losers = overview.loc[changes < 0].sort_values('Change (%)')
        a,b,c,d = st.columns(4)
        a.metric('Gainers', len(gainers))
        b.metric('Losers', len(losers))
        c.metric('Unavailable', int(changes.isna().sum()))
        d.metric('Average change', 'N/A' if changes.isna().all() else f'{changes.mean():.2f}%')
        st.write('Sample trend:', 'Unavailable' if changes.isna().all() else 'Bullish' if len(gainers)>len(losers) else 'Bearish' if len(losers)>len(gainers) else 'Neutral')
        a,b = st.columns(2)
        with a:
            st.markdown('**Top gainers**')
            v6_table(gainers.head(5))
        with b:
            st.markdown('**Top losers**')
            v6_table(losers.head(5))
        v6_table(overview)
        chart_data = overview.loc[changes.notna()].copy()
        if not chart_data.empty:
            chart_data['Direction'] = np.where(chart_data['Change (%)'] >= 0, 'Nonnegative', 'Negative')
            show_chart(px.bar(chart_data, x='Company', y='Change (%)', color='Direction', color_discrete_map={'Nonnegative':'#18764a','Negative':'#c90814'}))
        download_csv('Download Market CSV', overview, 'market_scan.csv')

with tabs[14]:
    st.subheader('PDF Report Downloads')
    st.caption('Generate a report snapshot, then download it. Stock report includes a prediction only if one has been generated for the selected stock.')
    report_type = st.selectbox('Report type', ['Stock analysis', 'Personal portfolio', 'Watchlist', 'Price alerts'], key='v6_report_type')
    report_signature = (report_type, ticker if report_type == 'Stock analysis' else None)
    if st.button('Generate PDF report', key='v6_pdf_generate', type="primary"):
        try:
            with st.spinner('Building PDF report...'):
                if report_type == 'Stock analysis':
                    pred = read_result('prediction', ticker)
                    details = None if pred is None else {'Current adjusted price': pred[0], 'Next-session predicted price': pred[1], 'Expected change (%)': pred[2], 'Currency': 'INR' if ticker.endswith('.NS') else 'USD'}
                    pdf = generate_stock_report(ticker, company, details)
                    filename = f'{ticker}_stock_analysis.pdf'
                else:
                    generator, filename = {'Personal portfolio': (generate_portfolio_report, 'portfolio_report.pdf'), 'Watchlist': (generate_watchlist_report, 'watchlist_report.pdf'), 'Price alerts': (generate_alert_report, 'price_alert_report.pdf')}[report_type]
                    pdf = generator()
                save_result('v6_pdf', report_signature, (pdf, filename))
        except Exception as exc:
            st.error(f'PDF generation failed: {exc}')
    report = read_result('v6_pdf', report_signature)
    if report is not None:
        st.download_button('Download PDF', data=report[0], file_name=report[1], mime='application/pdf', key='v6_pdf_download')
        st.caption('Regenerate after changing holdings, alerts or prices to update the snapshot.')


# ==========================================
# WEBSITE FOOTER
# ==========================================

st.divider()

st.markdown(
    "**StockPredict AI 6.0 — Intelligent Financial "
    "Forecasting and Analytics Platform**"
)

st.caption(
    "Developed using Python, PyTorch, LSTM, "
    "FinBERT, VADER, Pandas, Plotly and Streamlit."
)

st.caption(
    "Educational and research project. "
    "AI forecasts and historical simulations "
    "are not financial advice."
)

