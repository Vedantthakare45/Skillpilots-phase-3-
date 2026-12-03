"""Plots, predictions CSV and the Markdown performance report. No TensorFlow needed."""

import os
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

History = Dict[str, List[float]]


def write_predictions_csv(path: str, dates: Sequence, actual: Sequence[float],
                          predicted: Sequence[float], naive: Sequence[float]) -> None:
    """Date, Actual, Predicted, NaivePrevClose and the model's error, one row per test day."""
    df = pd.DataFrame({"Date": dates, "Actual": actual, "Predicted": predicted, "NaivePrevClose": naive})
    df["Error"] = df["Predicted"] - df["Actual"]
    df.to_csv(path, index=False)


def plot_forecast(dates: Sequence, actual: Sequence[float], predicted: Sequence[float], path: str,
                  title: str = "Test-period forecast") -> None:
    """Actual vs predicted prices over the held-out test period."""
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(dates, actual, label="Actual", color="#2d3436", linewidth=1.5)
    ax.plot(dates, predicted, label="LSTM prediction", color="#6c5ce7", linewidth=1.5)
    ax.set_title(title)
    ax.set_ylabel("Price")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training_curves(history: History, path: str) -> None:
    """Training and validation loss per epoch (loss is MSE on scaled prices)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["loss"], label="train")
    ax.plot(history["val_loss"], label="validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (scaled prices)")
    ax.set_title("Training curves")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_report_markdown(config: Dict[str, Any], metrics: Dict[str, float], sizes: Dict[str, int],
                          params: Dict[str, int], train_seconds: float, history: History,
                          test_period: Sequence[str]) -> str:
    """Assemble the Markdown performance report, including an honest read of the result."""
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    gain = metrics["improvement_over_naive_pct"]
    if gain > 0:
        verdict = (f"The LSTM's RMSE is {gain:.1f}% lower than the naive 'tomorrow = today' forecast.")
    else:
        verdict = (f"The LSTM is NOT better than the naive 'tomorrow = today' forecast "
                   f"(its RMSE is {abs(gain):.1f}% higher). This is common: daily stock prices are close "
                   "to a random walk.")
    lines = [
        f"# LSTM Stock Forecast: {config['symbol']}",
        "",
        "## Test-period results",
        "",
        f"Test period: {test_period[0]} to {test_period[1]} ({metrics['n_test']} trading days, never used in training).",
        "",
        "| Metric | LSTM | Naive (previous close) |",
        "|---|---|---|",
        f"| **RMSE** (price units) | **{metrics['rmse']:.4f}** | {metrics['naive_rmse']:.4f} |",
        f"| MAE (price units) | {metrics['mae']:.4f} | |",
        f"| MAPE | {metrics['mape_pct']:.2f}% | |",
        f"| Direction accuracy (up/down) | {100 * metrics['directional_accuracy']:.1f}% | |",
        "",
        verdict,
        "",
        "RMSE is computed after converting predictions back to real prices (inverse scaling), so it is in the "
        "same currency as the ticker.",
        "",
        "## Training",
        "",
        f"- Early stopping: {len(history['val_loss'])} epochs run, best epoch {best_epoch} "
        f"(patience {config['patience']}); the best weights are used",
        f"- Samples: {sizes['train']} train, {sizes['val']} validation, {sizes['test']} test",
        f"- Training time: {train_seconds / 60:.1f} min",
        "",
        "## Configuration",
        "",
        "| Setting | Value |",
        "|---|---|",
        f"| Data | {config['source']} |",
        f"| Look-back window | {config['window']} days |",
        f"| Model | {config['num_layers']} x LSTM({config['units']}) -> Dropout({config['dropout']}) -> Dense(1) |",
        f"| Parameters | {params['total']:,} |",
        f"| Optimizer | Adam, learning rate {config['lr']}, batch size {config['batch_size']}, loss MSE |",
        f"| Seed / deterministic | {config['seed']} / {config['deterministic']} |",
        "",
        "## Figures",
        "",
        "![Forecast](forecast.png)",
        "",
        "![Training curves](training_curves.png)",
        "",
        "Scaling used the training period only. This report is an experiment, not investment advice.",
    ]
    return "\n".join(lines) + "\n"


def write_report(output_dir: str, config: Dict[str, Any], metrics: Dict[str, float],
                 sizes: Dict[str, int], params: Dict[str, int], train_seconds: float,
                 history: History, dates: Sequence, actual: Sequence[float],
                 predicted: Sequence[float], naive: Sequence[float]) -> str:
    """Write report.md, forecast.png, training_curves.png and predictions.csv; return report path."""
    os.makedirs(output_dir, exist_ok=True)
    plot_forecast(dates, actual, predicted, os.path.join(output_dir, "forecast.png"),
                  f"{config['symbol']}: actual vs predicted (test period)")
    plot_training_curves(history, os.path.join(output_dir, "training_curves.png"))
    write_predictions_csv(os.path.join(output_dir, "predictions.csv"), dates, actual, predicted, naive)
    period = (str(pd.Timestamp(dates[0]).date()), str(pd.Timestamp(dates[-1]).date()))
    path = os.path.join(output_dir, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(build_report_markdown(config, metrics, sizes, params, train_seconds, history, period))
    return path
