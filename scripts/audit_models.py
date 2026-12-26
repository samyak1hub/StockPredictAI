"""Audit saved LSTM results; optionally verify model weights against live data.

Run from the repository: python scripts/audit_models.py [--live] [--check-horizons]
This is a diagnostic and does not train or overwrite the saved model artifacts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from forecast_engine import (  # noqa: E402
    evaluate_forecast,
    evaluation_dates,
    generate_forecast,
    load_forecast_model,
)


def compare_rmse(actual, predicted, baseline):
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    baseline_rmse = float(np.sqrt(np.mean((actual - baseline) ** 2)))
    return {
        "lstm_rmse": rmse,
        "baseline_rmse": baseline_rmse,
        "improvement_pct": (baseline_rmse - rmse) / baseline_rmse * 100
        if baseline_rmse else None,
    }


def audit_model(path: Path, live: bool, horizons: bool) -> dict:
    metadata = json.loads(path.read_text(encoding="utf-8"))
    ticker = metadata["ticker"]
    saved = pd.read_csv(
        path.with_name(f"{ticker}_results.csv"), parse_dates=["Date"]
    ).sort_values("Date")
    actual = saved.Actual_Price.to_numpy()
    predicted = saved.Predicted_Price.to_numpy()
    baseline = saved.Baseline_Price.to_numpy()
    result = {
        "ticker": ticker,
        "saved_test_rows": len(saved),
        "saved_test_start": str(saved.Date.iloc[0].date()),
        "saved_dataset_end": metadata["data_end"],
        "saved_test": compare_rmse(actual, predicted, baseline),
    }
    for key in ("lstm_rmse", "baseline_rmse"):
        if not np.isclose(result["saved_test"][key], metadata[key], rtol=1e-6):
            raise ValueError(f"{ticker}: stored {key} does not match its result CSV")

    if not live:
        return result

    # Allow enough pre-holdout history to replay 60 historical returns.
    start = (saved.Date.iloc[0] - pd.Timedelta(days=180)).date().isoformat()
    frame = yf.download(ticker, start=start, auto_adjust=True, progress=False,
                        threads=False, timeout=30)
    if frame.empty:
        raise ValueError(f"{ticker}: market history unavailable")
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    close = pd.to_numeric(frame["Close"], errors="coerce")
    close = close.replace([np.inf, -np.inf], np.nan).dropna()
    close = close[close > 0].sort_index()
    close = close[~close.index.duplicated(keep="last")]
    returns = np.log(close / close.shift(1)).dropna().to_numpy()
    prices = close.to_numpy()

    model, scaler = load_forecast_model(ticker)

    def predict_returns(indices):
        x = np.stack([returns[i - 61:i - 1] for i in indices])
        scaled = scaler.transform(x.reshape(-1, 1)).reshape(len(x), 60, 1)
        with torch.inference_mode():
            output = model(torch.tensor(scaled, dtype=torch.float32)).numpy()
        return scaler.inverse_transform(output).ravel()

    pairs = [(j, i) for j, i in enumerate(close.index.get_indexer(saved.Date)) if i >= 61]
    if pairs:
        replay = predict_returns([i for _, i in pairs])
        saved_returns = np.log(predicted / baseline)[[j for j, _ in pairs]]
        result["checkpoint_replay"] = {
            "rows": len(pairs),
            "mean_absolute_log_return_difference": float(np.mean(np.abs(replay - saved_returns))),
        }
    # Targets later than the entire saved data history: no training, validation
    # or previously reported test targets are included.
    indices = [i for i, day in enumerate(close.index)
               if i >= 61 and day > pd.Timestamp(metadata["data_end"])]
    if indices:
        returns_new = predict_returns(indices)
        previous = prices[np.asarray(indices) - 1]
        actual_new = prices[indices]
        forecast_new = previous * np.exp(returns_new)
        result["post_dataset"] = {
            "rows": len(indices),
            "first_target": str(close.index[indices[0]].date()),
            "last_target": str(close.index[indices[-1]].date()),
            **compare_rmse(actual_new, forecast_new, previous),
            "directional_accuracy_pct": float(
                (np.sign(actual_new - previous) == np.sign(forecast_new - previous)).mean() * 100
            ),
        }
    else:
        result["post_dataset"] = {"rows": 0, "note": "No newer targets available"}

    if horizons:
        holdout_start, _ = evaluation_dates(ticker)
        for days in (1, 7, 15, 30):
            history, forecast = generate_forecast(ticker, days)
            if (len(forecast) != days or not forecast.Date.is_monotonic_increasing
                    or forecast.Date.iloc[0] <= history.index[-1]
                    or not np.isfinite(forecast.Predicted_Price).all()
                    or (forecast.Predicted_Price <= 0).any()):
                raise ValueError(f"{ticker}: invalid {days}-session forecast")
            evaluated, metrics = evaluate_forecast(ticker, days)
            if (not 0 < len(evaluated) <= 60 or metrics["samples"] != len(evaluated)
                    or evaluated.Forecast_Origin.min() < holdout_start
                    or not (evaluated.Forecast_Date > evaluated.Forecast_Origin).all()
                    or not np.isfinite(evaluated.Predicted_Price).all()
                    or (evaluated.Predicted_Price <= 0).any()):
                raise ValueError(f"{ticker}: invalid {days}-session backtest")
        result["forecast_horizons_checked"] = [1, 7, 15, 30]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Download fresh market data and replay weights")
    parser.add_argument("--check-horizons", action="store_true", help="Also check all forecast and backtest horizons")
    args = parser.parse_args()
    torch.set_num_threads(1)
    paths = sorted((ROOT / "models").glob("*_metrics.json"))
    if not paths:
        parser.error("No saved model metadata found")
    for path in paths:
        print(json.dumps(audit_model(path, args.live or args.check_horizons, args.check_horizons)))


if __name__ == "__main__":
    main()
