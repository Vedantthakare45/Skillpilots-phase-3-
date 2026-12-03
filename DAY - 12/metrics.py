"""Step 5: forecast error metrics in real price units, with a naive baseline for context."""

from typing import Dict

import numpy as np


def _check(actual: np.ndarray, predicted: np.ndarray) -> None:
    if actual.shape != predicted.shape:
        raise ValueError(f"Shape mismatch: actual {actual.shape} vs predicted {predicted.shape}.")
    if actual.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")


def rmse(actual, predicted) -> float:
    """Root mean squared error, in the same units as the prices."""
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    _check(actual, predicted)
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mae(actual, predicted) -> float:
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    _check(actual, predicted)
    return float(np.mean(np.abs(actual - predicted)))


def mape(actual, predicted) -> float:
    """Mean absolute percentage error in percent (days with a price of 0 are ignored)."""
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    _check(actual, predicted)
    nonzero = actual != 0
    if not nonzero.any():
        raise ValueError("MAPE is undefined when every actual price is 0.")
    return float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100)


def evaluate_forecast(actual, predicted, naive) -> Dict[str, float]:
    """RMSE, MAE, MAPE and direction accuracy of `predicted`, compared with the `naive` forecast.

    naive: the previous day's price for every test day ("tomorrow = today"). Stock prices
    are close to a random walk, so this is the bar a forecasting model has to beat.
    improvement_over_naive_pct > 0 means the model's RMSE is lower than the naive RMSE.
    """
    actual, predicted, naive = (np.asarray(a, dtype=float) for a in (actual, predicted, naive))
    _check(actual, predicted)
    _check(actual, naive)

    model_rmse, naive_rmse = rmse(actual, predicted), rmse(actual, naive)
    moved = np.sign(actual - naive)                 # did the price go up or down vs the previous day?
    called = np.sign(predicted - naive)             # did the model say up or down?
    return {
        "rmse": model_rmse,
        "mae": mae(actual, predicted),
        "mape_pct": mape(actual, predicted),
        "naive_rmse": naive_rmse,
        "improvement_over_naive_pct": float(100 * (naive_rmse - model_rmse) / naive_rmse) if naive_rmse else 0.0,
        "directional_accuracy": float(np.mean(moved == called)),
        "n_test": int(actual.size),
    }
