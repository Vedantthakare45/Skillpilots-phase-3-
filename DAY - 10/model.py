"""LSTM sentiment model: Embedding -> LSTM -> Dense output."""

from typing import Tuple

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


def build_lstm_model(vocab_size: int, max_len: int = 256, embed_dim: int = 128,
                     lstm_units: int = 64, dropout: float = 0.3,
                     bidirectional: bool = False) -> keras.Model:
    """Binary sentiment classifier.

    Input:  int32 ids of shape (batch, max_len); id 0 is padding.
    Layers: Embedding (padding masked) -> LSTM -> Dropout -> Dense(1, sigmoid).
    Output: probability that the review is positive.

    Dropout is a separate layer (not LSTM's own dropout arguments), which keeps the
    LSTM eligible for the fast cuDNN GPU kernel.
    """
    lstm = layers.LSTM(lstm_units)
    model = keras.Sequential(
        [
            keras.Input(shape=(max_len,), dtype="int32"),
            layers.Embedding(vocab_size, embed_dim, mask_zero=True),   # padding is ignored by the LSTM
            layers.Bidirectional(lstm) if bidirectional else lstm,
            layers.Dropout(dropout),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="lstm_sentiment",
    )
    return model


def compile_model(model: keras.Model, lr: float = 1e-3) -> None:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )


def count_params(model: keras.Model) -> Tuple[int, int]:
    """Return (trainable parameters, total parameters)."""
    trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    total = sum(int(np.prod(w.shape)) for w in model.weights)
    return trainable, total
