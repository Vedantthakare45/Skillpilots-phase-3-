#!/usr/bin/env python3
"""Build, train, evaluate and save a simple feed-forward network on MNIST.

Steps:
  1. Load the MNIST dataset from Keras datasets
  2. Normalize pixel values and reshape the data
  3. Define a Sequential model with input, hidden and output layers
  4. Compile, train and evaluate the model; save it to a .h5 file

Usage:
    pip install -r requirements-mnist.txt
    python mnist_train.py                          # 5 epochs -> models/mnist_mlp.h5
    python mnist_train.py --epochs 10 --hidden 256 --out models/mnist_big.h5

Load the saved model later with:
    from tensorflow import keras
    model = keras.models.load_model("models/mnist_mlp.h5")
"""

import argparse
import sys
from pathlib import Path

import numpy as np

IMG_PIXELS = 28 * 28  # 784 inputs
NUM_CLASSES = 10
DEFAULT_OUT = "models/mnist_mlp.h5"


# --------------------------------------------------------------------------
# Step 1: load MNIST
# --------------------------------------------------------------------------
def load_mnist():
    """Return ((x_train, y_train), (x_test, y_test)) from keras.datasets.mnist.

    Downloads the data to ~/.keras/datasets on first use (needs internet).
    """
    from tensorflow import keras

    return keras.datasets.mnist.load_data()


# --------------------------------------------------------------------------
# Step 2: normalize and reshape (NumPy only)
# --------------------------------------------------------------------------
def preprocess(x):
    """Scale pixels from 0-255 to 0-1 and flatten each 28x28 image to 784 values."""
    x = np.asarray(x)
    if x.ndim != 3 or x.shape[1:] != (28, 28):
        raise ValueError(f"Expected images of shape (n, 28, 28), got {x.shape}.")
    if x.size and (x.min() < 0 or x.max() > 255):
        raise ValueError("Pixel values must be between 0 and 255.")
    return (x.astype("float32") / 255.0).reshape(len(x), IMG_PIXELS)


# --------------------------------------------------------------------------
# Step 3: Sequential model
# --------------------------------------------------------------------------
def build_model(hidden_units=128, dropout=0.2):
    """Input(784) -> Dense(hidden, relu) -> Dropout -> Dense(10, softmax)."""
    from tensorflow import keras
    from tensorflow.keras import layers

    if hidden_units < 1:
        raise ValueError("hidden_units must be >= 1.")
    if not 0 <= dropout < 1:
        raise ValueError("dropout must be in [0, 1).")

    return keras.Sequential(
        [
            keras.Input(shape=(IMG_PIXELS,)),  # input layer
            layers.Dense(hidden_units, activation="relu"),  # hidden layer
            layers.Dropout(dropout),
            layers.Dense(NUM_CLASSES, activation="softmax"),  # output layer: one probability per digit
        ],
        name="mnist_mlp",
    )


# --------------------------------------------------------------------------
# Step 4: compile, train, evaluate, save
# --------------------------------------------------------------------------
def compile_model(model):
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",  # labels are integers 0-9
        metrics=["accuracy"],
    )
    return model


def save_h5(model, path):
    """Save to a legacy HDF5 (.h5) file and check it reloads with identical predictions."""
    from tensorflow import keras

    path = Path(path)
    if path.suffix != ".h5":
        raise ValueError("Output file must end in .h5")
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)

    reloaded = keras.models.load_model(path)
    probe = np.random.default_rng(0).random((5, IMG_PIXELS), dtype="float32")
    if not np.allclose(model.predict(probe, verbose=0), reloaded.predict(probe, verbose=0), atol=1e-5):
        raise RuntimeError(f"Saved model {path} does not reproduce the original predictions.")
    return path


def run(epochs=5, batch_size=128, hidden_units=128, out=DEFAULT_OUT, seed=42):
    """Full pipeline. Returns a dict with test accuracy, loss and the saved path."""
    from tensorflow import keras

    keras.utils.set_random_seed(seed)

    (x_train, y_train), (x_test, y_test) = load_mnist()
    x_train, x_test = preprocess(x_train), preprocess(x_test)

    model = compile_model(build_model(hidden_units))
    model.summary()
    model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size, validation_split=0.1, verbose=2)

    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss: {loss:.4f}  Test accuracy: {acc:.4f}")

    path = save_h5(model, out)
    print(f"Saved model to {path}")
    return {"test_loss": float(loss), "test_accuracy": float(acc), "model_path": str(path)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Train a feed-forward network on MNIST")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--hidden", type=int, default=128, help="units in the hidden layer")
    p.add_argument("--out", default=DEFAULT_OUT, help="output .h5 file")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    try:
        run(args.epochs, args.batch_size, args.hidden, args.out, args.seed)
    except ImportError as e:
        print(f"error: {e}\nInstall the requirements with: pip install -r requirements-mnist.txt", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
