

import os
import json
import joblib
import numpy as np
import pandas as pd
import yfinance as yf
import torch
import torch.nn as nn
import streamlit as st
import pandas_market_calendars as mcal

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")


# LSTM architecture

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


# Load company-specific model

@st.cache_resource
def load_forecast_model(ticker):

    model_path = os.path.join(
        MODEL_DIR, f"{ticker}_model.pth"
    )

    scaler_path = os.path.join(
        MODEL_DIR, f"{ticker}_scaler.pkl"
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


# Download historical data

@st.cache_data(ttl=900)
def get_forecast_data(ticker):

    data = yf.download(
        ticker,
        period="1y",
        auto_adjust=True,
        progress=False,
        threads=False,
        timeout=30,
    )

    if data.empty:
        data = yf.Ticker(ticker).history(
            period="1y", auto_adjust=True, timeout=30
        )

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    if data.empty or "Close" not in data.columns:
        raise ValueError("Historical data unavailable.")

    close = pd.to_numeric(data["Close"], errors="coerce")
    close = close.replace([np.inf, -np.inf], np.nan).dropna()
    close = close[close > 0]
    close.index = pd.to_datetime(close.index)
    if close.index.tz is not None:
        close.index = close.index.tz_localize(None)
    close = close[~close.index.duplicated(keep="last")].sort_index()
    if len(close) < 61:
        raise ValueError("At least 61 valid closing prices are required.")
    return close


# Recursive forecasting

def recursive_prediction(
    model, scaler, recent_returns, current_price, days
):

    values = np.asarray(recent_returns, dtype=float).reshape(-1)[-60:]
    if len(values) < 60 or not np.isfinite(values).all():
        raise ValueError("At least 60 finite returns are required.")
    if not np.isfinite(current_price) or current_price <= 0:
        raise ValueError("Current price must be positive and finite.")
    if days not in (1, 7, 15, 30):
        raise ValueError("Unsupported forecast duration.")

    sequence = scaler.transform(values.reshape(-1, 1)).flatten()
    if not np.isfinite(sequence).all():
        raise ValueError("Scaled returns must be finite.")

    predicted_prices = []

    price = float(current_price)

    with torch.no_grad():

        for day in range(days):

            inputs = torch.tensor(
                sequence.reshape(1, 60, 1),
                dtype=torch.float32
            )

            prediction = model(inputs).numpy()

            scaled_return = float(prediction[0, 0])

            predicted_return = float(
                scaler.inverse_transform(
                    prediction
                )[0, 0]
            )

            price = price * np.exp(predicted_return)
            if not np.isfinite(price) or price <= 0:
                raise ValueError("Model produced an invalid predicted price.")

            predicted_prices.append(price)

            sequence = np.append(
                sequence[1:],
                scaled_return
            )

    return np.asarray(predicted_prices)


# Exchange-specific scheduled sessions for the supported NSE and Nasdaq stocks.
def next_trading_sessions(ticker, last_date, days):
    if days not in (1, 7, 15, 30):
        raise ValueError("Unsupported forecast duration.")
    calendar = mcal.get_calendar("NSE" if ticker.endswith(".NS") else "NASDAQ")
    start = pd.Timestamp(last_date).date() + pd.Timedelta(days=1)
    # Allow extra calendar days for weekends and holidays; never silently
    # invent dates when the calendar cannot cover the requested horizon.
    end = start + pd.Timedelta(days=days * 3 + 14)
    sessions = calendar.valid_days(start_date=start, end_date=end)
    if len(sessions) < days:
        raise ValueError("Exchange calendar does not cover this forecast horizon.")
    return sessions[:days].tz_localize(None)


def evaluation_dates(ticker):
    """Return the first held-out target and the complete saved dataset end."""
    metrics_path = os.path.join(MODEL_DIR, f"{ticker}_metrics.json")
    with open(metrics_path, encoding="utf-8") as file:
        metadata = json.load(file)
    data_end = pd.Timestamp(metadata["data_end"]).normalize()
    if metadata.get("holdout_start"):
        holdout_start = pd.Timestamp(metadata["holdout_start"]).normalize()
    else:
        # Original models did not store the split date in metadata.
        # Their saved one-session test results identify the held-out dates.
        results_path = os.path.join(MODEL_DIR, f"{ticker}_results.csv")
        dates = pd.to_datetime(pd.read_csv(results_path, usecols=["Date"])["Date"])
        holdout_start = dates.min().normalize()
    if pd.isna(holdout_start) or pd.isna(data_end) or holdout_start > data_end:
        raise ValueError("Invalid saved evaluation dates.")
    return holdout_start, data_end


# Generate future forecasts

def generate_forecast(ticker, days=7):

    if days not in [1, 7, 15, 30]:

        raise ValueError("Unsupported forecast duration.")

    model, scaler = load_forecast_model(ticker)

    close = get_forecast_data(ticker)

    returns = np.log(
        close / close.shift(1)
    ).dropna()

    current_price = float(close.iloc[-1])

    predicted_prices = recursive_prediction(
        model,
        scaler,
        returns.tail(60).to_numpy(),
        current_price,
        days
    )

    # Scheduled exchange sessions, rather than all weekdays.
    future_dates = next_trading_sessions(ticker, close.index[-1], days)

    forecast = pd.DataFrame({
        "Date": future_dates,
        "Trading_Session": np.arange(1, days + 1),
        "Predicted_Price": predicted_prices,
        "Baseline_Price": current_price
    })

    forecast["Expected_Return_Pct"] = (
        (forecast["Predicted_Price"] / current_price) - 1
    ) * 100

    return close, forecast


# Historical multi-day backtesting

@st.cache_data(ttl=3600)
def evaluate_forecast(ticker, days=7):
    if days not in (1, 7, 15, 30):
        raise ValueError("Unsupported forecast duration.")
    holdout_start, data_end = evaluation_dates(ticker)

    model, scaler = load_forecast_model(ticker)

    close = get_forecast_data(ticker)

    returns = np.log(
        close / close.shift(1)
    ).dropna()

    prices = close.to_numpy()

    return_values = returns.to_numpy()

    records = []

    # Evaluate up to 60 recent forecast origins, never before the saved
    # held-out split (the training and model-selection periods are excluded).
    start = max(
        60,
        len(prices) - days - 60,
        int(close.index.searchsorted(holdout_start, side="left")),
    )

    end = len(prices) - days

    for i in range(start, end):

        recent_returns = return_values[i-60:i]

        current_price = prices[i]

        predicted = recursive_prediction(
            model,
            scaler,
            recent_returns,
            current_price,
            days
        )

        actual_price = prices[i + days]

        records.append({
            "Forecast_Origin": close.index[i],
            "Forecast_Date": close.index[i + days],
            "Actual_Price": actual_price,
            "Predicted_Price": predicted[-1],
            "Baseline_Price": current_price
        })

    results = pd.DataFrame(records)

    if results.empty:

        raise ValueError(
            "Insufficient held-out data for historical evaluation."
        )

    lstm_error = (
        results["Actual_Price"]
        - results["Predicted_Price"]
    )

    baseline_error = (
        results["Actual_Price"]
        - results["Baseline_Price"]
    )

    lstm_rmse = float(
        np.sqrt(np.mean(lstm_error ** 2))
    )

    baseline_rmse = float(
        np.sqrt(np.mean(baseline_error ** 2))
    )

    mae = float(
        np.mean(np.abs(lstm_error))
    )

    improvement = (
        (baseline_rmse - lstm_rmse)
        / baseline_rmse
    ) * 100 if baseline_rmse > 0 else 0.0

    metrics = {
        "horizon": days,
        "samples": len(results),
        "lstm_rmse": lstm_rmse,
        "baseline_rmse": baseline_rmse,
        "mae": mae,
        "improvement": improvement,
        "first_origin": str(results["Forecast_Origin"].iloc[0].date()),
        "last_origin": str(results["Forecast_Origin"].iloc[-1].date()),
        "post_dataset_samples": int((results["Forecast_Origin"] >= data_end).sum()),
    }

    return results, metrics

