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

from model_registry import save_model

MODEL_NAME = "diabetes-regressor"


def main() -> None:
    data = load_diabetes()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )

    params = {"alpha": 1.0}
    model = Ridge(**params).fit(X_train, y_train)

    pred = model.predict(X_test)
    metrics = {
        "r2": round(float(r2_score(y_test, pred)), 4),
        "rmse": round(float(mean_squared_error(y_test, pred) ** 0.5), 4),
    }

    meta = save_model(
        model,
        name=MODEL_NAME,
        model_type="Ridge",
        parameters={**params, "feature_names": list(data.feature_names)},
        metrics=metrics,
    )
    print(f"Saved {meta['model_file']} (v{meta['version']}) metrics={metrics}")


if __name__ == "__main__":
    main()
