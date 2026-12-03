"""Step 2: scale the price column and build fixed look-back input sequences.

Key points that keep the evaluation honest:
  * the scaler is fitted on the TRAINING period only (no information from the future);
  * the test period is the final stretch of the series (never shuffled into training);
  * the first test samples use the last `window` training days as input, which is fine
    because those prices were already known when the forecast is made.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd


class PriceScaler:
    """Min-max scaling to [0, 1] with min and max taken from the fitted (training) prices."""

    def __init__(self) -> None:
        self.data_min: Optional[float] = None
        self.data_max: Optional[float] = None

    def fit(self, values: np.ndarray) -> "PriceScaler":
        values = np.asarray(values, dtype=float)
        if values.size == 0:
            raise ValueError("Cannot fit a scaler on empty data.")
        lo, hi = float(values.min()), float(values.max())
        if hi == lo:
            raise ValueError("Prices are constant in the training period; cannot scale them.")
        self.data_min, self.data_max = lo, hi
        return self

    def _check(self) -> None:
        if self.data_min is None:
            raise RuntimeError("Scaler is not fitted. Call fit() first.")

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Scale prices. Values outside the training range map outside [0, 1] (that is expected)."""
        self._check()
        return (np.asarray(values, dtype=float) - self.data_min) / (self.data_max - self.data_min)

    def inverse_transform(self, scaled: np.ndarray) -> np.ndarray:
        """Convert scaled values back to real prices."""
        self._check()
        return np.asarray(scaled, dtype=float) * (self.data_max - self.data_min) + self.data_min

    def to_dict(self) -> Dict[str, float]:
        self._check()
        return {"data_min": self.data_min, "data_max": self.data_max}

    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> "PriceScaler":
        scaler = cls()
        scaler.data_min, scaler.data_max = float(data["data_min"]), float(data["data_max"])
        return scaler


def make_sequences(values: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    """Turn a 1-D series into supervised samples.

    X has shape (samples, window, 1): `window` consecutive values.
    y has shape (samples,): the value right after each window.
    Sample i uses values[i : i+window] to predict values[i+window].
    """
    values = np.asarray(values, dtype=float)
    if window < 1:
        raise ValueError("window must be at least 1.")
    if len(values) <= window:
        raise ValueError(f"Need more than {window} prices to build sequences, got {len(values)}.")
    windows = np.lib.stride_tricks.sliding_window_view(values, window)[:-1]
    return windows[..., np.newaxis].copy(), values[window:].copy()


def split_index(n: int, test_fraction: float = 0.2, dates: Optional[pd.DatetimeIndex] = None,
                test_start: Optional[str] = None) -> int:
    """Number of rows that belong to the training period (the rest is the test period).

    With `test_start` (a date) the test period starts on that date; otherwise the last
    `test_fraction` of the rows are used.
    """
    if test_start is not None:
        if dates is None:
            raise ValueError("dates are required when test_start is given.")
        return int(dates.searchsorted(pd.Timestamp(test_start)))
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1 (exclusive).")
    return int(round(n * (1 - test_fraction)))


@dataclass
class Datasets:
    """Everything the training script needs."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray           # scaled targets
    scaler: PriceScaler
    test_dates: pd.DatetimeIndex
    actual_test: np.ndarray      # real prices of the test period
    naive_test: np.ndarray       # previous day's real price for each test day (baseline forecast)
    split: int                   # number of training rows
    window: int

    def sizes(self) -> Dict[str, Any]:
        return {"train": len(self.y_train), "val": len(self.y_val), "test": len(self.y_test),
                "train_rows": self.split}


def build_datasets(prices: pd.Series, window: int = 60, test_fraction: float = 0.2,
                   test_start: Optional[str] = None, val_fraction: float = 0.1) -> Datasets:
    """Chronological train / validation / test sets from a price Series indexed by date.

    The validation set is the last `val_fraction` of the training samples (used for
    early stopping); the test set is the held-out final period.
    """
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1 (exclusive).")
    values = prices.to_numpy(dtype=float)
    n = len(values)
    split = split_index(n, test_fraction, prices.index, test_start)
    if split >= n:
        raise ValueError("The test period is empty: choose an earlier test start or a larger test fraction.")
    if split - window < 5:
        raise ValueError(f"The training period has only {split} prices, too few for a window of {window}. "
                         "Use more history, a smaller window or a smaller test period.")

    scaler = PriceScaler().fit(values[:split])           # training prices only: no leakage
    X, y = make_sequences(scaler.transform(values), window)
    target_index = np.arange(window, n)                  # position of the price each sample predicts
    is_train = target_index < split

    X_trainval, y_trainval = X[is_train], y[is_train]
    n_val = max(1, int(len(X_trainval) * val_fraction))
    return Datasets(
        X_train=X_trainval[:-n_val], y_train=y_trainval[:-n_val],
        X_val=X_trainval[-n_val:], y_val=y_trainval[-n_val:],
        X_test=X[~is_train], y_test=y[~is_train],
        scaler=scaler,
        test_dates=prices.index[split:],
        actual_test=values[split:],
        naive_test=values[split - 1:-1],
        split=split,
        window=window,
    )
