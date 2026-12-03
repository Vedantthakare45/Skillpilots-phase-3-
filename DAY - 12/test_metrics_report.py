"""Tests for metrics, the report, the CLI and (with TensorFlow) the model.

Tests named test_real_* need a working TensorFlow install.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

import report
import train
from metrics import evaluate_forecast, mae, mape, rmse


# ---------- metrics ----------
def test_rmse_known_value():
    assert rmse([10, 20, 30, 40], [11, 19, 31, 39]) == pytest.approx(1.0)
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))


def test_rmse_zero_for_perfect_forecast():
    assert rmse([1, 2, 3], [1, 2, 3]) == 0


def test_mae_and_mape_known_values():
    assert mae([10, 20], [12, 18]) == pytest.approx(2.0)
    assert mape([100, 200], [110, 180]) == pytest.approx(10.0)


def test_mape_ignores_zero_actuals_and_rejects_all_zero():
    assert mape([0, 100], [5, 110]) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        mape([0, 0], [1, 1])


@pytest.mark.parametrize("fn", [rmse, mae, mape])
def test_metrics_reject_bad_shapes(fn):
    with pytest.raises(ValueError, match="Shape mismatch"):
        fn([1, 2, 3], [1, 2])
    with pytest.raises(ValueError, match="empty"):
        fn([], [])


def test_evaluate_forecast_against_naive_baseline():
    actual = np.array([101.0, 103.0, 102.0, 105.0])
    naive = np.array([100.0, 101.0, 103.0, 102.0])      # previous day's price
    m = evaluate_forecast(actual, actual, naive)         # a perfect forecast
    assert m["rmse"] == 0 and m["improvement_over_naive_pct"] == pytest.approx(100.0)
    assert m["directional_accuracy"] == 1.0 and m["n_test"] == 4
    same = evaluate_forecast(actual, naive, naive)       # forecasting "same as yesterday"
    assert same["rmse"] == pytest.approx(same["naive_rmse"]) and same["improvement_over_naive_pct"] == pytest.approx(0)


def test_evaluate_forecast_worse_than_naive_is_negative():
    actual, naive = np.array([10.0, 11.0, 12.0]), np.array([9.9, 10.9, 11.9])
    assert evaluate_forecast(actual, actual + 5, naive)["improvement_over_naive_pct"] < 0


def test_directional_accuracy_counts_up_down_calls():
    naive = np.array([10.0, 10.0, 10.0, 10.0])
    actual = np.array([11.0, 9.0, 11.0, 9.0])            # up, down, up, down
    predicted = np.array([12.0, 8.0, 8.0, 12.0])         # up, down, down, up
    assert evaluate_forecast(actual, predicted, naive)["directional_accuracy"] == pytest.approx(0.5)


# ---------- report ----------
HISTORY = {"loss": [0.05, 0.02, 0.01, 0.009], "val_loss": [0.06, 0.03, 0.02, 0.025]}
CONFIG = {"symbol": "AAPL", "source": "Yahoo Finance", "window": 60, "num_layers": 1, "units": 64,
          "dropout": 0.2, "lr": 0.001, "batch_size": 32, "seed": 42, "deterministic": False, "patience": 8}
METRICS = {"rmse": 2.5, "mae": 2.0, "mape_pct": 1.2, "naive_rmse": 2.0, "improvement_over_naive_pct": -25.0,
           "directional_accuracy": 0.52, "n_test": 100}
SIZES = {"train": 800, "val": 90, "test": 100}


def markdown(metrics=METRICS):
    return report.build_report_markdown(CONFIG, metrics, SIZES, {"total": 17_000}, 120.0, HISTORY,
                                        ("2025-01-02", "2025-05-30"))


def test_report_contains_key_results():
    md = markdown()
    for text in ("LSTM Stock Forecast: AAPL", "**2.5000**", "2.0000", "2025-01-02 to 2025-05-30",
                 "100 trading days", "best epoch 3", "800 train", "17,000", "LSTM(64)", "![Forecast](forecast.png)",
                 "not investment advice"):
        assert text in md, text


def test_report_is_honest_when_model_loses_to_naive():
    assert "NOT better than the naive" in markdown()
    assert "25.0% higher" in markdown()


def test_report_says_so_when_model_beats_naive():
    md = markdown({**METRICS, "improvement_over_naive_pct": 12.5})
    assert "12.5% lower than the naive" in md and "NOT better" not in md


def test_write_report_creates_all_files(tmp_path):
    dates = pd.bdate_range("2025-01-02", periods=4)
    path = report.write_report(str(tmp_path / "out"), CONFIG, METRICS, SIZES, {"total": 1}, 5.0, HISTORY,
                               dates, [1.0, 2.0, 3.0, 4.0], [1.1, 2.1, 2.9, 4.2], [0.9, 1.0, 2.0, 3.0])
    assert path.endswith("report.md")
    for name in ("report.md", "forecast.png", "training_curves.png", "predictions.csv"):
        assert os.path.getsize(tmp_path / "out" / name) > 50
    df = pd.read_csv(tmp_path / "out" / "predictions.csv")
    assert df.columns.tolist() == ["Date", "Actual", "Predicted", "NaivePrevClose", "Error"]
    assert df["Error"].round(6).tolist() == [0.1, 0.1, -0.1, 0.2]


# ---------- CLI ----------
def test_cli_defaults():
    a = train.parse_args([])
    assert a.ticker == "AAPL" and a.symbol == "AAPL" and a.window == 60 and a.test_fraction == 0.2
    assert a.output_dir.replace("\\", "/") == "outputs/AAPL" and a.csv is None and a.demo is False


def test_cli_symbol_and_output_dir_follow_the_source():
    assert train.parse_args(["--ticker", "msft"]).symbol == "MSFT"
    assert train.parse_args(["--demo"]).symbol == "DEMO"
    assert train.parse_args(["--csv", "data/my_prices.csv"]).symbol == "my_prices"
    assert train.parse_args(["--ticker", "tsla", "--output-dir", "x"]).output_dir == "x"


def test_load_price_series_demo_and_csv(tmp_path):
    df, source = train.load_price_series(train.parse_args(["--demo"]))
    assert len(df) == 1500 and "synthetic" in source
    csv = tmp_path / "p.csv"
    csv.write_text("Date,Close\n2020-01-01,1\n2020-01-02,2\n")
    df, source = train.load_price_series(train.parse_args(["--csv", str(csv)]))
    assert df["Close"].tolist() == [1, 2] and source == str(csv)


# ---------- real TensorFlow ----------
def test_real_model_input_and_output_shapes():
    pytest.importorskip("tensorflow")
    from model import build_lstm_model, count_params

    for layers in (1, 2):
        model = build_lstm_model(window=20, units=8, num_layers=layers)
        assert model.input_shape == (None, 20, 1) and model.output_shape == (None, 1)
        assert model.predict(np.zeros((3, 20, 1)), verbose=0).shape == (3, 1)
        trainable, total = count_params(model)
        assert trainable == total > 0


def test_real_model_rejects_zero_layers():
    pytest.importorskip("tensorflow")
    from model import build_lstm_model

    with pytest.raises(ValueError):
        build_lstm_model(window=10, num_layers=0)


def test_real_lstm_learns_a_sine_wave():
    pytest.importorskip("tensorflow")
    from model import build_lstm_model, compile_model
    from preprocessing import build_datasets

    series = pd.Series(100 + 10 * np.sin(np.arange(400) / 8), index=pd.bdate_range("2020-01-01", periods=400))
    ds = build_datasets(series, window=20, test_fraction=0.2)
    model = build_lstm_model(window=20, units=16)
    compile_model(model, lr=1e-2)
    history = model.fit(ds.X_train, ds.y_train, epochs=15, batch_size=32, verbose=0)
    assert history.history["loss"][-1] < history.history["loss"][0]
    predicted = ds.scaler.inverse_transform(model.predict(ds.X_test, verbose=0).ravel())
    assert evaluate_forecast(ds.actual_test, predicted, ds.naive_test)["rmse"] < 10      # far below the wave's amplitude
