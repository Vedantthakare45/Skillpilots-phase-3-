# LSTM Stock Price Forecasting

Train an LSTM on a stock's historical closing prices, predict a **held-out test period**, convert the predictions back to real prices and measure the **RMSE**. The report also compares the LSTM with a naive "tomorrow = today" forecast, because that is the bar any stock model has to clear.

Put all files in **one folder** (they import each other).

## Files

| File | Purpose |
|------|---------|
| `data.py` | Step 1: prices into a pandas DataFrame (Yahoo Finance with CSV caching, your own CSV, or synthetic demo data) |
| `preprocessing.py` | Step 2: min-max scaling and look-back sequences; chronological train / validation / test split |
| `model.py` | Step 3: LSTM with input shape `(window, 1)` and a `Dense(1)` output |
| `train.py` | Step 4-5: command-line entry point: train, predict, inverse-scale, compute RMSE, write the report |
| `metrics.py` | RMSE, MAE, MAPE, direction accuracy, naive baseline |
| `report.py` | Plots, `predictions.csv` and `report.md` |
| `seeding.py` | Seeds Python, NumPy and TensorFlow |
| `test_*.py` | pytest suite |

## Setup

Use Python 3.9 to 3.12.

```bash
pip install -r requirements.txt
pytest -q          # optional
```

## Usage

```bash
python train.py --ticker AAPL                              # download from Yahoo Finance
python train.py --ticker MSFT --start 2012-01-01 --window 90 --units 128
python train.py --ticker AAPL --test-start 2025-01-01      # test period starts on a given date
python train.py --csv prices.csv                           # your own CSV (works offline)
python train.py --demo                                     # synthetic prices, no internet needed
```

Results go to `outputs/<TICKER>/`:

| File | Content |
|---|---|
| `report.md` | RMSE (and MAE, MAPE, direction accuracy) next to the naive baseline, training summary, configuration |
| `forecast.png` | actual vs predicted prices over the test period |
| `training_curves.png` | training and validation loss per epoch |
| `predictions.csv` | Date, Actual, Predicted, NaivePrevClose, Error for every test day |
| `model.keras`, `config.json`, `metrics.json` | the trained model, the settings (including the scaler's min and max) and the metrics |

## The five steps

1. **Download into a DataFrame.** `yf.Ticker(ticker).history(...)` returns adjusted daily prices. They are cached as `data/<TICKER>_<start>_<end>.csv`, so later runs are instant, work offline and give the same data. Use `--refresh` to download again (needed to get newer prices when no `--end` is given).
2. **Scale and build sequences.** The `Close` column is min-max scaled to [0, 1] and turned into samples: each sample is the last `--window` days (default 60) and its target is the next day's scaled price.
3. **LSTM model.** `Input(window, 1)` -> `LSTM(units)` -> `Dropout` -> `Dense(1)`; MSE loss, Adam optimizer. `--num-layers 2` stacks two LSTM layers.
4. **Train, then predict the held-out test period.** The last 20% of the series (`--test-fraction`) or everything from `--test-start` is held out and never used in training. The last 10% of the training samples is a validation set for early stopping (best weights are restored).
5. **Inverse-scale and compute RMSE.** Predictions are converted back to real prices and compared with the actual prices, so the **RMSE is in the ticker's currency** (for example dollars).

## Avoiding the common forecasting mistakes

- **No look-ahead in scaling:** the scaler's min and max come from the training period only. Test prices above the training maximum scale to values above 1, as they should.
- **No shuffling across time:** the split is chronological. (Training samples are shuffled only inside the training period.)
- **Test windows use only past data:** the first test samples take their input window from the last training days, which were known at that time.
- **Honest baseline:** `NaivePrevClose` is yesterday's price. Daily stock prices are close to a random walk, so an LSTM often scores about the same RMSE as this baseline, or slightly worse. The report states plainly which one wins. In the plot, a model that mostly copies yesterday's price shows up as a prediction line that lags the actual line by a day.

## CSV format

```
Date,Close
2024-01-02,185.64
2024-01-03,184.25
```

Column names are matched case-insensitively (`--date-col`, `--price-col` choose other names). Rows without a price are dropped, duplicate dates keep the last row, and rows are sorted by date.

## All options

| Flag | Default | Meaning |
|---|---|---|
| `--ticker`, `--start`, `--end` | AAPL, 2015-01-01, today | what to download |
| `--csv`, `--date-col`, `--price-col` | none, Date, Close | use your own prices |
| `--demo` | off | synthetic prices (a random walk with a slow cycle, not market data) |
| `--cache-dir`, `--refresh` | data, off | download cache |
| `--window` | 60 | look-back days |
| `--test-fraction`, `--test-start` | 0.2, none | held-out test period |
| `--val-fraction` | 0.1 | validation share for early stopping |
| `--units`, `--num-layers`, `--dropout` | 64, 1, 0.2 | model size |
| `--epochs`, `--batch-size`, `--patience`, `--lr` | 50, 32, 8, 1e-3 | training |
| `--seed`, `--deterministic` | 42, off | reproducibility (`--deterministic` is slower on GPU) |
| `--output-dir` | outputs/<TICKER> | |

## Notes

- Yahoo Finance data is accessed through the unofficial `yfinance` package; it can break or change, and Yahoo's terms apply. If a download fails, use `--csv` with data exported from any source, or `--demo`.
- This is a learning experiment, not investment advice. A low RMSE on past data does not mean a profitable trading strategy.

## Tests

```bash
pytest -q
```

Covers scaling (fitted on training data only), sequence building and alignment, the chronological split and leakage checks (scaler range, training targets, first test window, naive baseline), CSV loading, the Yahoo Finance download with caching (tested with a stand-in), synthetic data, all metrics, the report and the command line. Tests named `test_real_*` build a real LSTM, including one that checks it learns a sine wave.
