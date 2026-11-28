

import os
import joblib
import numpy as np
import pandas as pd
import yfinance as yf
import torch
import torch.nn as nn
import streamlit as st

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
        progress=False
    )

    if isinstance(data.columns, pd.MultiIndex):

        data.columns = data.columns.get_level_values(0)

    if data.empty:

        raise ValueError("Historical data unavailable.")

    return data["Close"].dropna()


# Recursive forecasting

def recursive_prediction(
    model, scaler, recent_returns, current_price, days
):

    sequence = scaler.transform(
        np.asarray(recent_returns).reshape(-1, 1)
    ).flatten()

    sequence = sequence[-60:].copy()

    if len(sequence) < 60:

        raise ValueError("At least 60 returns are required.")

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

            predicted_prices.append(price)

            sequence = np.append(
                sequence[1:],
                scaled_return
            )

    return np.asarray(predicted_prices)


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

    # Approximate future weekdays

    future_dates = pd.bdate_range(
        start=close.index[-1] + pd.Timedelta(days=1),
        periods=days
    )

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

    model, scaler = load_forecast_model(ticker)

    close = get_forecast_data(ticker)

    returns = np.log(
        close / close.shift(1)
    ).dropna()

    prices = close.to_numpy()

    return_values = returns.to_numpy()

    records = []

    # Evaluate up to 60 recent forecast origins

    start = max(
        60,
        len(prices) - days - 60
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
            "Forecast_Date": close.index[i + days],
            "Actual_Price": actual_price,
            "Predicted_Price": predicted[-1],
            "Baseline_Price": current_price
        })

    results = pd.DataFrame(records)

    if results.empty:

        raise ValueError(
            "Insufficient data for historical evaluation."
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
        "improvement": improvement
    }

    return results, metrics
