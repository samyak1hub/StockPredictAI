# Model audit — 26 December 2026

## Scope and verdict

All six committed LSTM checkpoints and their scalers were loaded on CPU with PyTorch 2.15.0. The archived one-session test results were independently recomputed and the checkpoints were replayed using fresh adjusted-close Yahoo Finance history. This is an experimental research project, not a validated trading system.

The original 70% training / 15% validation / 15% test chronological split, past-only 60-return input windows, training-only scaler fit, and validation-based early stopping do not show direct future-row leakage in the reviewed code. The exact historical training data snapshot is not preserved, so this is not a proof of reproducibility for the complete training process. The originally reported test set starts 2025-05-30 and ends 2026-11-27.

## Historical saved test

| Ticker | Samples | LSTM RMSE | Last-price RMSE | Improvement |
|---|---:|---:|---:|---:|
| AAPL | 377 | 4.2532 | 4.2694 | +0.377% |
| HDFCBANK.NS | 371 | 10.6450 | 10.6126 | -0.304% |
| INFY.NS | 371 | 22.7297 | 22.6860 | -0.193% |
| RELIANCE.NS | 371 | 18.5198 | 18.4926 | -0.147% |
| SBIN.NS | 371 | 13.7893 | 13.8161 | +0.194% |
| TCS.NS | 371 | 43.4288 | 43.3697 | -0.136% |

The metrics match all six JSON files. Only Apple and SBI showed slightly lower saved-test RMSE. The model replay's mean absolute log-return difference versus the archived predictions was below 4.4e-8 for every checkpoint.

## Strictly newer targets

A separate one-session rolling diagnostic used only target dates **2026-11-30 through 2026-12-24**, after the full saved data end (2026-11-27). Each prediction used 60 observed preceding log returns and the original saved weights/scaler; no retraining or fitting on newer data took place. The baseline forecast equals the previous observed closing price.

| Ticker | New targets | LSTM RMSE | Last-price RMSE | Improvement | Direction matches |
|---|---:|---:|---:|---:|---:|
| AAPL | 19 | 4.5823 | 4.5094 | -1.615% | 36.8% |
| HDFCBANK.NS | 19 | 7.4208 | 7.4056 | -0.206% | 47.4% |
| INFY.NS | 19 | 23.6527 | 23.5278 | -0.531% | 42.1% |
| RELIANCE.NS | 19 | 15.6984 | 15.2608 | -2.868% | 26.3% |
| SBIN.NS | 19 | 19.6748 | 19.5922 | -0.422% | 52.6% |
| TCS.NS | 19 | 49.0716 | 48.9790 | -0.189% | 47.4% |

**None of the six checkpoints beat persistence on this small newer sample.** Direction matches measure sign agreement, not accuracy of predicted prices or strategy performance. Nineteen sessions per ticker are too few for robust inference. The newer check is a retrospective diagnostic on fresh provider data, not a prospectively preregistered trading trial. Adjusted historical prices can be revised; errors are in each ticker's own currency and cannot be aggregated directly. No profit, investment recommendation, or evidence of predictive superiority is claimed.

## Correctness fixes

- Replace weekday-only forecast dates with exchange-specific scheduled sessions. Both [Nasdaq](https://www.nasdaq.com/market-activity/stock-market-holiday-schedule) and [NSE](https://archives.nseindia.com/content/circulars/CMTR71775.pdf) list 25 December 2026 as closed. The next session after 24 December is 28 December in the tested calendars. Exchange schedules may be revised.
- Restrict rolling backtest origins to the saved held-out split, show origin dates and the count originating at or after the full dataset end, and validate non-finite inputs.
- Record explicit split dates for future training runs and make importing training code side-effect free.
- Correct the default session-storage description; keep the local SQLite option available.
- Add the exchange calendar and SOCKS support dependencies; no model weights were replaced.

## Reproduce

```bash
python -m unittest discover -s tests -v
python scripts/audit_models.py
python scripts/audit_models.py --live --check-horizons
```

The live check uses external market data. Results will change with the provider's data and audit date. A CPU PyTorch 2.15 build was used, and both FinBERT (actual pretrained checkpoint) and VADER were tested with live headlines. All six LSTM checkpoints produced finite positive forecasts for 1, 7, 15, and 30 sessions; each corresponding held-out rolling backtest passed structural checks (24 forecasts and 24 backtests).

## Next evaluation priorities

1. Freeze dated datasets, recorded exchange sessions, split cutoffs and dependency versions.
2. Pre-register walk-forward evaluations across several market regimes and compare persistence, regularized linear models and LSTMs.
3. Report per-stock return-sign accuracy, MAE/RMSE and uncertainty; include transaction costs only in separate strategy simulations.
4. Keep the persistence baseline and experimental warning visible until a robust independent improvement is established.
