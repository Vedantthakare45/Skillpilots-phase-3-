#!/usr/bin/env python3
"""Train a regression model and save it to the versioned model registry.

Uses the scikit-learn diabetes dataset (10 numeric features) so the Flask
service has a real model to serve. Run:

    python train_model.py
"""

from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from model_registry import DEFAULT_REGISTRY, save_model

MODEL_NAME = "diabetes-regressor"


def load_data():
    """Return (X, y, feature_names) for the diabetes dataset."""
    data = load_diabetes()
    return data.data, data.target, list(data.feature_names)


def split_data(X, y, test_size=0.2, random_state=42):
    """Split into train/test sets (deterministic for a fixed random_state)."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1 (exclusive).")
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train(X_train, y_train, alpha=1.0):
    """Fit and return a Ridge regression model."""
    return Ridge(alpha=alpha).fit(X_train, y_train)


def evaluate(model, X_test, y_test):
    """Return rounded R^2 and RMSE for the model on the test set."""
    pred = model.predict(X_test)
    return {
        "r2": round(float(r2_score(y_test, pred)), 4),
        "rmse": round(float(mean_squared_error(y_test, pred) ** 0.5), 4),
    }


def run(registry_dir=DEFAULT_REGISTRY, alpha=1.0):
    """Full pipeline: load, split, train, evaluate, save. Returns metadata."""
    X, y, feature_names = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = train(X_train, y_train, alpha=alpha)
    metrics = evaluate(model, X_test, y_test)
    return save_model(
        model,
        name=MODEL_NAME,
        model_type="Ridge",
        parameters={"alpha": alpha, "feature_names": feature_names},
        metrics=metrics,
        registry_dir=registry_dir,
    )


def main() -> None:
    meta = run()
    print(f"Saved {meta['model_file']} (v{meta['version']}) metrics={meta['metrics']}")


if __name__ == "__main__":
    main()
