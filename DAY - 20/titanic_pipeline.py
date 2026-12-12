#!/usr/bin/env python3
"""Titanic survival: preprocessing + feature selection + Gradient Boosting, scored with ROC-AUC.

Steps:
  1. Load the Titanic CSV and do exploratory cleaning
  2. Encode categorical features (Sex, Embarked) and fill missing values
  3. Split into train/test and apply StandardScaler
  4. Build a Pipeline with SelectKBest and GradientBoostingClassifier
  5. Train the pipeline, predict on the test set and compute ROC-AUC

Imputing, encoding and scaling (steps 2-3) live INSIDE the pipeline, so they are
fitted on the training rows only and nothing from the test set leaks into training.

Usage:
    python titanic_pipeline.py --data train.csv
    python titanic_pipeline.py --data train.csv --k 6 --test-size 0.25

Expects the standard Kaggle Titanic train.csv columns:
    Survived, Pclass, Sex, Age, SibSp, Parch, Fare, Embarked  (Name, Ticket, Cabin, PassengerId are ignored)
"""

import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Survived"
NUMERIC = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CATEGORICAL = ["Sex", "Embarked"]
FEATURES = NUMERIC + CATEGORICAL
REQUIRED = [TARGET] + FEATURES


# --------------------------------------------------------------------------
# Step 1: load + exploratory cleaning
# --------------------------------------------------------------------------
def clean_data(df: pd.DataFrame):
    """Return (clean_df, report). Only row-level cleaning happens here (no statistics
    are learned from the data), so it is safe to do before the train/test split."""
    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV is missing required columns: {missing_cols}")

    report = {"rows_in": len(df)}
    df = df[REQUIRED].copy()

    # Normalise text columns
    for col in CATEGORICAL:
        df[col] = df[col].astype("string").str.strip()
    df["Sex"] = df["Sex"].str.lower()
    df["Embarked"] = df["Embarked"].str.upper()
    df.loc[~df["Sex"].isin(["male", "female"]), "Sex"] = pd.NA
    df.loc[~df["Embarked"].isin(["S", "C", "Q"]), "Embarked"] = pd.NA

    # Numeric columns: coerce junk to NaN, treat impossible values as missing
    for col in NUMERIC + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.loc[(df["Age"] <= 0) | (df["Age"] > 120), "Age"] = pd.NA
    df.loc[df["Fare"] < 0, "Fare"] = pd.NA

    # Rows without a valid label cannot be used
    df = df[df[TARGET].isin([0, 1])]
    report["dropped_bad_target"] = report["rows_in"] - len(df)

    before = len(df)
    df = df.drop_duplicates()
    report["dropped_duplicates"] = before - len(df)

    df[TARGET] = df[TARGET].astype(int)
    # Plain object columns with NaN (not pandas' string dtype / pd.NA), which scikit-learn expects
    for col in CATEGORICAL:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    df = df.reset_index(drop=True)
    report["rows_out"] = len(df)
    report["missing_per_column"] = {c: int(n) for c, n in df.isna().sum().items() if n}
    report["survival_rate"] = round(float(df[TARGET].mean()), 3) if len(df) else None
    return df, report


def load_data(path):
    return clean_data(pd.read_csv(path))


# --------------------------------------------------------------------------
# Steps 2 + 4: preprocessing and pipeline
# --------------------------------------------------------------------------
def build_pipeline(k=8, random_state=42):
    """ColumnTransformer (impute / encode / scale) -> SelectKBest -> GradientBoosting."""
    preprocess = ColumnTransformer(
        [
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                NUMERIC,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL,
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocess", preprocess),
            ("select", SelectKBest(score_func=f_classif, k=k)),
            ("model", GradientBoostingClassifier(random_state=random_state)),
        ]
    )


# --------------------------------------------------------------------------
# Steps 3 + 5: split, train, evaluate
# --------------------------------------------------------------------------
def selected_features(pipe):
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    mask = pipe.named_steps["select"].get_support()
    return [str(n).split("__", 1)[-1] for n in names[mask]]


def run(df, k=8, test_size=0.2, random_state=42, cv=5):
    """Split, fit the pipeline on the training rows, score ROC-AUC on the test rows."""
    n_encoded = len(NUMERIC) + df["Sex"].nunique(dropna=True) + df["Embarked"].nunique(dropna=True)
    if not 1 <= k <= n_encoded:
        raise ValueError(f"k must be between 1 and {n_encoded} (number of encoded features).")
    if df[TARGET].nunique() < 2:
        raise ValueError("Need both survivors and non-survivors in the data.")

    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipe = build_pipeline(k=k, random_state=random_state)
    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]
    result = {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "selected_features": selected_features(pipe),
    }
    if cv:
        scores = cross_val_score(
            build_pipeline(k=k, random_state=random_state), X_train, y_train,
            cv=StratifiedKFold(cv, shuffle=True, random_state=random_state), scoring="roc_auc",
        )
        result["cv_roc_auc_mean"] = float(scores.mean())
        result["cv_roc_auc_std"] = float(scores.std())
    return pipe, result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Titanic Gradient Boosting pipeline with ROC-AUC")
    p.add_argument("--data", required=True, help="path to Titanic train.csv")
    p.add_argument("--k", type=int, default=8, help="features kept by SelectKBest")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    try:
        df, report = load_data(args.data)
        print(f"Loaded {report['rows_in']} rows -> {report['rows_out']} after cleaning "
              f"({report['dropped_bad_target']} bad labels, {report['dropped_duplicates']} duplicates dropped)")
        print(f"Survival rate: {report['survival_rate']}  Missing values: {report['missing_per_column'] or 'none'}")
        _, res = run(df, args.k, args.test_size, args.seed)
    except FileNotFoundError:
        print(f"error: file not found: {args.data}", file=sys.stderr)
        return 1
    except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    print(f"Train/test rows: {res['n_train']}/{res['n_test']}")
    print(f"Selected features: {', '.join(res['selected_features'])}")
    if "cv_roc_auc_mean" in res:
        print(f"Cross-validated ROC-AUC (train): {res['cv_roc_auc_mean']:.3f} +/- {res['cv_roc_auc_std']:.3f}")
    print(f"Test ROC-AUC: {res['roc_auc']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
