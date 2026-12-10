#!/usr/bin/env python3
"""Flask service that serves predictions from the saved regression model.

Run:
    python train_model.py        # once, to save a model into the registry
    python app.py                # start the server on http://127.0.0.1:5000

Environment variables:
    MODEL_NAME       registry name of the model   (default: diabetes-regressor)
    MODEL_VERSION    specific version number       (default: latest)
    REGISTRY_DIR     registry folder               (default: model_registry)
    HOST             interface to bind             (default: 127.0.0.1; Docker uses 0.0.0.0)
    PORT             port to listen on             (default: 5000)
"""

import os

import numpy as np
from flask import Flask, jsonify, request

from model_registry import RegistryError, load_model

MODEL_NAME = os.environ.get("MODEL_NAME", "diabetes-regressor")
MODEL_VERSION = int(os.environ["MODEL_VERSION"]) if os.environ.get("MODEL_VERSION") else None
REGISTRY_DIR = os.environ.get("REGISTRY_DIR", "model_registry")

app = Flask(__name__)

# Step 1: load the serialized model once, at startup.
try:
    model, metadata = load_model(MODEL_NAME, MODEL_VERSION, REGISTRY_DIR)
except RegistryError as e:
    raise SystemExit(f"Could not load model '{MODEL_NAME}': {e}\nRun `python train_model.py` first.")

N_FEATURES = getattr(model, "n_features_in_", None)
FEATURE_NAMES = metadata.get("parameters", {}).get("feature_names")


def _error(message: str, status: int = 400):
    return jsonify({"error": message}), status


@app.get("/")
def health():
    return jsonify(
        {
            "status": "ok",
            "model": metadata["name"],
            "version": metadata["version"],
            "model_type": metadata["model_type"],
            "n_features": N_FEATURES,
            "feature_names": FEATURE_NAMES,
            "metrics": metadata.get("metrics", {}),
        }
    )


# Step 2: POST /predict that parses input features from JSON.
@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        return _error("Request body must be valid JSON with Content-Type: application/json.")
    if not isinstance(payload, dict) or "features" not in payload:
        return _error('JSON body must be an object with a "features" key.')

    features = payload["features"]

    # Accept one row [1, 2, ...] or many rows [[1, 2, ...], [3, 4, ...]].
    # Step 3: convert to a NumPy array.
    try:
        X = np.array(features, dtype=float)
    except (TypeError, ValueError):
        return _error('"features" must contain only numbers.')

    single = X.ndim == 1
    if single:
        X = X.reshape(1, -1)
    if X.ndim != 2 or X.shape[0] == 0:
        return _error('"features" must be a list of numbers or a list of such lists.')
    if not np.isfinite(X).all():
        return _error('"features" must not contain NaN or infinity.')
    if N_FEATURES is not None and X.shape[1] != N_FEATURES:
        return _error(f"Expected {N_FEATURES} features per row, got {X.shape[1]}.")

    # Step 3 (cont.) + Step 4: call model.predict and return JSON.
    preds = model.predict(X).tolist()
    return jsonify(
        {
            "prediction": preds[0] if single else preds,
            "model": metadata["name"],
            "version": metadata["version"],
        }
    )


@app.errorhandler(404)
def not_found(_):
    return _error("Not found.", 404)


@app.errorhandler(405)
def method_not_allowed(_):
    return _error("Method not allowed.", 405)


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)))
