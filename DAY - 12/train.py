"""Train an LSTM to forecast a stock's closing price and evaluate it with RMSE.

Examples
--------
python train.py --ticker AAPL                          # download from Yahoo Finance
python train.py --ticker MSFT --start 2012-01-01 --window 90 --units 128
python train.py --ticker AAPL --test-start 2025-01-01  # test period begins on a date
python train.py --csv prices.csv                       # your own Date,Close CSV (works offline)
python train.py --demo                                 # synthetic prices, no internet needed
"""

import argparse
import json
import os
import time
from typing import Any, Dict, Optional

from tensorflow import keras

from data import PRICE_COLUMN, load_prices, make_synthetic_prices, read_price_csv
from metrics import evaluate_forecast
from model import build_lstm_model, compile_model, count_params
from preprocessing import build_datasets
from report import write_report
from seeding import set_global_seed


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LSTM stock-price forecasting with RMSE evaluation.")
    d = p.add_argument_group("data (choose one source)")
    d.add_argument("--ticker", default="AAPL", help="Yahoo Finance ticker symbol (default: AAPL)")
    d.add_argument("--start", default="2015-01-01", help="first date to download")
    d.add_argument("--end", default=None, help="last date to download (default: today)")
    d.add_argument("--csv", default=None, help="read prices from a CSV instead of downloading")
    d.add_argument("--date-col", default="Date")
    d.add_argument("--price-col", default=PRICE_COLUMN)
    d.add_argument("--demo", action="store_true", help="use synthetic prices (no internet)")
    d.add_argument("--cache-dir", default="data", help="downloaded prices are cached here as CSV")
    d.add_argument("--refresh", action="store_true", help="download again even if cached")

    s = p.add_argument_group("sequences and split")
    s.add_argument("--window", type=int, default=60, help="look-back window in days")
    s.add_argument("--test-fraction", type=float, default=0.2, help="last fraction of the data held out")
    s.add_argument("--test-start", default=None, help="date where the test period starts (overrides fraction)")
    s.add_argument("--val-fraction", type=float, default=0.1, help="end of training data used for early stopping")

    m = p.add_argument_group("model and training")
    m.add_argument("--units", type=int, default=64)
    m.add_argument("--num-layers", type=int, default=1)
    m.add_argument("--dropout", type=float, default=0.2)
    m.add_argument("--epochs", type=int, default=50, help="maximum epochs (early stopping may end sooner)")
    m.add_argument("--batch-size", type=int, default=32)
    m.add_argument("--patience", type=int, default=8, help="early-stopping patience (epochs)")
    m.add_argument("--lr", type=float, default=1e-3)
    m.add_argument("--seed", type=int, default=42)
    m.add_argument("--deterministic", action="store_true", help="exactly repeatable run (slower on GPU)")
    m.add_argument("--output-dir", default=None, help="default: outputs/<TICKER>")
    args = p.parse_args(argv)

    args.symbol = "DEMO" if args.demo else (os.path.splitext(os.path.basename(args.csv))[0] if args.csv
                                            else args.ticker.upper())
    if args.output_dir is None:
        args.output_dir = os.path.join("outputs", args.symbol)
    return args


def load_price_series(args: argparse.Namespace):
    """Step 1: the price DataFrame from Yahoo Finance, a CSV file or synthetic data."""
    if args.demo:
        return make_synthetic_prices(seed=args.seed), "synthetic demo prices"
    if args.csv:
        return read_price_csv(args.csv, args.date_col, args.price_col), args.csv
    df = load_prices(args.ticker, args.start, args.end, args.cache_dir, args.refresh)
    return df, f"Yahoo Finance ({args.ticker.upper()}), cached in {args.cache_dir}/"


def run(args: argparse.Namespace) -> Dict[str, Any]:
    """Full pipeline: download -> scale + sequences -> LSTM -> train -> predict -> inverse-scale -> RMSE."""
    set_global_seed(args.seed, args.deterministic)

    df, source = load_price_series(args)                                                    # step 1
    prices = df[PRICE_COLUMN]
    print(f"{args.symbol}: {len(prices)} daily prices, {prices.index[0].date()} to {prices.index[-1].date()}")

    ds = build_datasets(prices, args.window, args.test_fraction, args.test_start, args.val_fraction)  # step 2
    sizes = ds.sizes()
    print(f"Samples: {sizes}   test period starts {ds.test_dates[0].date()}")

    model = build_lstm_model(args.window, args.units, args.dropout, args.num_layers)        # step 3
    compile_model(model, args.lr)
    model.summary()

    callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                               restore_best_weights=True, verbose=1)]
    start = time.perf_counter()                                                              # step 4
    history = model.fit(ds.X_train, ds.y_train, validation_data=(ds.X_val, ds.y_val),
                        epochs=args.epochs, batch_size=args.batch_size, callbacks=callbacks,
                        shuffle=True, verbose=2)
    train_seconds = time.perf_counter() - start
    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}

    scaled_pred = model.predict(ds.X_test, batch_size=args.batch_size, verbose=0).ravel()   # steps 4-5
    predicted = ds.scaler.inverse_transform(scaled_pred)                                     # back to real prices
    metrics = evaluate_forecast(ds.actual_test, predicted, ds.naive_test)
    print(f"\nTest RMSE: {metrics['rmse']:.4f}   (naive previous-close RMSE: {metrics['naive_rmse']:.4f})")

    os.makedirs(args.output_dir, exist_ok=True)
    trainable, total = count_params(model)
    config = {**vars(args), "source": source, "scaler": ds.scaler.to_dict()}
    model.save(os.path.join(args.output_dir, "model.keras"))
    with open(os.path.join(args.output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    report_path = write_report(args.output_dir, config, metrics, sizes,
                               {"trainable": trainable, "total": total}, train_seconds, hist,
                               ds.test_dates, ds.actual_test, predicted, ds.naive_test)
    print(f"Saved model, metrics and report to {args.output_dir}/   Report: {report_path}")
    return {"metrics": metrics, "report": report_path}


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
