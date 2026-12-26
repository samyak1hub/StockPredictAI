"""Offline regression tests for the forecast pipeline (no external API calls)."""
import importlib
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

import forecast_engine as fe


class ForecastRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exchange_holidays(self):
        for ticker in ("AAPL", "RELIANCE.NS"):
            dates = fe.next_trading_sessions(ticker, "2026-12-24", 7)
            self.assertEqual(len(dates), 7)
            self.assertEqual(dates[0], pd.Timestamp("2026-12-28"))
            self.assertNotIn(pd.Timestamp("2026-12-25"), dates)
            self.assertTrue(dates.is_monotonic_increasing)

    def test_supported_horizons(self):
        for days in (1, 7, 15, 30):
            self.assertEqual(len(fe.next_trading_sessions("AAPL", "2026-12-24", days)), days)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            fe.next_trading_sessions("AAPL", "2026-12-24", 0)

    def test_invalid_recursive_inputs(self):
        model = fe.AdvancedLSTM().eval()
        scaler = StandardScaler().fit(np.zeros((60, 1)))
        with self.assertRaisesRegex(ValueError, "finite returns"):
            fe.recursive_prediction(model, scaler, np.full(60, np.nan), 100, 1)
        with self.assertRaisesRegex(ValueError, "positive and finite"):
            fe.recursive_prediction(model, scaler, np.zeros(60), 0, 1)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            fe.recursive_prediction(model, scaler, np.zeros(60), 100, 0)

    def test_evaluation_excludes_validation_period(self):
        dates = pd.bdate_range("2025-01-01", periods=180)
        close = pd.Series(np.linspace(100, 160, len(dates)), index=dates)
        holdout_start, data_end = dates[140], dates[160]
        model = object()
        scaler = object()
        def fake_forecast(model, scaler, recent_returns, current_price, days):
            self.assertEqual(len(recent_returns), 60)
            return np.full(days, current_price)
        with patch.object(fe, "get_forecast_data", return_value=close), \
             patch.object(fe, "evaluation_dates", return_value=(holdout_start, data_end)), \
             patch.object(fe, "load_forecast_model", return_value=(model, scaler)), \
             patch.object(fe, "recursive_prediction", side_effect=fake_forecast):
            result, metrics = fe.evaluate_forecast.__wrapped__("TEST", 7)
            self.assertGreaterEqual(result.Forecast_Origin.min(), holdout_start)
            self.assertTrue((result.Forecast_Date > result.Forecast_Origin).all())
            self.assertEqual(metrics["post_dataset_samples"],
                             (result.Forecast_Origin >= data_end).sum())
            self.assertAlmostEqual(metrics["lstm_rmse"], metrics["baseline_rmse"])

    def test_evaluation_rejects_data_before_holdout(self):
        dates = pd.bdate_range("2025-01-01", periods=100)
        close = pd.Series(np.linspace(100, 160, len(dates)), index=dates)
        with patch.object(fe, "get_forecast_data", return_value=close), \
             patch.object(fe, "evaluation_dates", return_value=(dates[-1], dates[-1])), \
             patch.object(fe, "load_forecast_model", return_value=(object(), object())):
            with self.assertRaisesRegex(ValueError, "held-out"):
                fe.evaluate_forecast.__wrapped__("TEST", 7)

    def test_training_import_is_side_effect_free(self):
        with patch("yfinance.download") as download:
            import train_models
            importlib.reload(train_models)
            download.assert_not_called()

    def test_saved_metadata_matches_holdout_dates(self):
        for path in Path(fe.MODEL_DIR).glob("*_metrics.json"):
            ticker = path.name.removesuffix("_metrics.json")
            start, end = fe.evaluation_dates(ticker)
            dates = pd.to_datetime(pd.read_csv(
                Path(fe.MODEL_DIR) / f"{ticker}_results.csv", usecols=["Date"]
            )["Date"])
            self.assertEqual(start, dates.min())
            self.assertEqual(end, dates.max())


if __name__ == "__main__":
    unittest.main()
