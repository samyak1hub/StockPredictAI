
from pathlib import Path
import copy
import json
import joblib
import numpy as np
import pandas as pd
import yfinance as yf
import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from torch.utils.data import TensorDataset, DataLoader

MODEL_DIR = Path(__file__).resolve().parent / "models"

# Companies to train

tickers = [
    "AAPL",
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "SBIN.NS",
    "HDFCBANK.NS"
]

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


def train_stock(ticker):

    print(f"\nTraining model for {ticker}")
    torch.manual_seed(42)
    np.random.seed(42)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    data = yf.download(
        ticker,
        period="10y",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        print("No data available")
        return

    close = pd.to_numeric(data["Close"].squeeze(), errors="coerce")
    close = close.replace([np.inf, -np.inf], np.nan).dropna()
    close = close[close > 0].sort_index()
    close = close[~close.index.duplicated(keep="last")]

    returns = np.log(
        close / close.shift(1)
    ).dropna()

    values = returns.to_numpy().reshape(-1, 1)

    if len(values) < 300:
        print("Insufficient data")
        return

    train_size = int(len(values) * 0.70)
    val_size = int(len(values) * 0.85)

    scaler = StandardScaler()
    scaler.fit(values[:train_size])

    scaled = scaler.transform(values)

    X, y = [], []

    for i in range(60, len(scaled)):
        X.append(scaled[i-60:i])
        y.append(scaled[i])

    X = torch.tensor(
        np.array(X),
        dtype=torch.float32
    )

    y = torch.tensor(
        np.array(y),
        dtype=torch.float32
    )

    train_end = train_size - 60
    val_end = val_size - 60

    X_train = X[:train_end]
    y_train = y[:train_end]

    X_val = X[train_end:val_end]
    y_val = y[train_end:val_end]

    X_test = X[val_end:]
    y_test = y[val_end:]

    model = AdvancedLSTM()

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001
    )

    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=64,
        shuffle=True
    )

    best_loss = float("inf")
    best_model = None
    counter = 0

    # Model training

    for epoch in range(50):

        model.train()

        for inputs, targets in loader:

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = criterion(outputs, targets)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

        model.eval()

        with torch.no_grad():
            val_loss = criterion(
                model(X_val), y_val
            ).item()

        print(
            f"{ticker} | Epoch {epoch+1}/50 | "
            f"Validation Loss: {val_loss:.6f}"
        )

        if val_loss < best_loss:

            best_loss = val_loss

            best_model = copy.deepcopy(
                model.state_dict()
            )

            counter = 0

        else:

            counter += 1

            if counter >= 7:
                print("Early stopping")
                break

    if best_model is None:
        print("Training failed")
        return

    model.load_state_dict(best_model)
    model.eval()

    # Model evaluation

    with torch.no_grad():
        predictions = model(X_test).numpy()

    predicted_returns = scaler.inverse_transform(
        predictions
    ).flatten()

    test_dates = returns.index[val_size:]

    previous_prices = close.shift(1).loc[
        test_dates
    ].to_numpy()

    actual_prices = close.loc[
        test_dates
    ].to_numpy()

    predicted_prices = previous_prices * np.exp(
        predicted_returns
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_prices, predicted_prices
        )
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(
            actual_prices, previous_prices
        )
    )

    improvement = (
        (baseline_rmse - rmse) /
        baseline_rmse
    ) * 100 if baseline_rmse > 0 else 0.0

    # Save model and scaler

    torch.save(
        model.state_dict(),
        MODEL_DIR / f"{ticker}_model.pth"
    )

    joblib.dump(
        scaler,
        MODEL_DIR / f"{ticker}_scaler.pkl"
    )

    metrics = {
        "ticker": ticker,
        "lstm_rmse": float(rmse),
        "baseline_rmse": float(baseline_rmse),
        "improvement": float(improvement),
        "sequence_length": 60,
        "train_end": str(returns.index[train_size - 1].date()),
        "validation_end": str(returns.index[val_size - 1].date()),
        "holdout_start": str(returns.index[val_size].date()),
        "data_end": str(close.index[-1].date())
    }

    with open(
        MODEL_DIR / f"{ticker}_metrics.json", "w"
    ) as f:

        json.dump(metrics, f, indent=4)

    results = pd.DataFrame({
        "Date": test_dates,
        "Actual_Price": actual_prices,
        "Predicted_Price": predicted_prices,
        "Baseline_Price": previous_prices
    })

    results.to_csv(
        MODEL_DIR / f"{ticker}_results.csv",
        index=False
    )

    print(f"\n{ticker} Training Completed")
    print(f"LSTM RMSE: {rmse:.4f}")
    print(f"Baseline RMSE: {baseline_rmse:.4f}")
    print(f"Improvement: {improvement:.2f}%")


# Train all companies only when explicitly invoked as a script.

if __name__ == "__main__":
    for ticker in tickers:
        try:
            train_stock(ticker)
        except Exception as e:
            print(f"Error training {ticker}: {e}")
    print("\nAll training tasks finished!")

