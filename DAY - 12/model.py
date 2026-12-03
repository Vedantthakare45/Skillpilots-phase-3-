"""Step 3: LSTM forecasting model: sequences of `window` prices in, next price out."""

from typing import Tuple

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


def build_lstm_model(window: int, units: int = 64, dropout: float = 0.2, num_layers: int = 1,
                     n_features: int = 1) -> keras.Model:
    """LSTM regression model.

    Input:  (window, n_features), here one feature (the scaled closing price).
    Layers: LSTM (x num_layers) -> Dropout -> Dense(1).
    Output: the scaled price of the next day.
    """
    if num_layers < 1:
        raise ValueError("num_layers must be at least 1.")
    stack = [keras.Input(shape=(window, n_features))]
    for i in range(num_layers):
        last = i == num_layers - 1
        stack.append(layers.LSTM(units, return_sequences=not last))   # earlier layers pass the full sequence on
    stack += [layers.Dropout(dropout), layers.Dense(1)]
    return keras.Sequential(stack, name="lstm_forecaster")


def compile_model(model: keras.Model, lr: float = 1e-3) -> None:
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse")


def count_params(model: keras.Model) -> Tuple[int, int]:
    """Return (trainable parameters, total parameters)."""
    trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    total = sum(int(np.prod(w.shape)) for w in model.weights)
    return trainable, total
