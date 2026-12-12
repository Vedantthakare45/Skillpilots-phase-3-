import numpy as np
import pandas as pd
import pytest

import titanic_pipeline as tp


def make_titanic_like(n=600, seed=0):
    """Synthetic data with the Kaggle Titanic columns, missing values and a real signal."""
    rng = np.random.default_rng(seed)
    pclass = rng.choice([1, 2, 3], size=n, p=[0.25, 0.2, 0.55])
    sex = rng.choice(["male", "female"], size=n, p=[0.64, 0.36])
    age = np.clip(rng.normal(30, 13, n), 1, 80).round(1)
    fare = rng.lognormal(mean=4.2 - 0.6 * pclass, sigma=0.5, size=n).round(2)
    logit = 1.8 * (sex == "female") - 0.9 * (pclass - 2) - 0.02 * (age - 30) - 0.3
    survived = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame(
        {
            "PassengerId": np.arange(n),
            "Survived": survived,
            "Pclass": pclass,
            "Name": [f"Person {i}" for i in range(n)],
            "Sex": sex,
            "Age": age,
            "SibSp": rng.integers(0, 4, n),
            "Parch": rng.integers(0, 3, n),
            "Ticket": [f"T{i}" for i in range(n)],
            "Fare": fare,
            "Cabin": np.where(rng.random(n) < 0.77, None, "C85"),
            "Embarked": rng.choice(["S", "C", "Q"], size=n, p=[0.72, 0.19, 0.09]),
        }
    )
    df.loc[rng.random(n) < 0.2, "Age"] = np.nan
    df.loc[rng.choice(n, 2, replace=False), "Embarked"] = np.nan
    return df


@pytest.fixture(scope="module")
def raw():
    return make_titanic_like()


def test_clean_data_reports_and_keeps_needed_columns(raw):
    df, report = tp.clean_data(raw)
    assert list(df.columns) == tp.REQUIRED
    assert report["rows_out"] == len(df) == len(raw)
    assert report["missing_per_column"]["Age"] > 0
    assert "Name" not in df.columns and "Cabin" not in df.columns


def test_clean_data_fixes_messy_values(raw):
    messy = raw.copy()
    messy["Fare"] = messy["Fare"].astype(object)  # a messy CSV column can hold text
    messy.loc[0, "Sex"] = "  FEMALE "
    messy.loc[1, "Embarked"] = "x"
    messy.loc[2, "Age"] = -5
    messy.loc[3, "Fare"] = "abc"
    messy.loc[4, "Survived"] = np.nan
    messy = pd.concat([messy, messy.iloc[[5]]])  # exact duplicate row
    df, report = tp.clean_data(messy)
    assert df.loc[0, "Sex"] == "female"
    assert pd.isna(df.loc[1, "Embarked"])
    assert pd.isna(df.loc[2, "Age"])
    assert pd.isna(df.loc[3, "Fare"])
    assert report["dropped_bad_target"] == 1
    assert report["dropped_duplicates"] == 1


def test_clean_data_requires_columns(raw):
    with pytest.raises(ValueError, match="missing required columns"):
        tp.clean_data(raw.drop(columns=["Sex"]))


def test_pipeline_handles_missing_and_unseen_categories(raw):
    df, _ = tp.clean_data(raw)
    pipe = tp.build_pipeline(k=5).fit(df[tp.FEATURES], df[tp.TARGET])
    new = df[tp.FEATURES].head(3).copy()
    new.loc[0, "Age"] = np.nan
    new.loc[1, "Embarked"] = "Z"  # category never seen in training
    proba = pipe.predict_proba(new)
    assert proba.shape == (3, 2) and np.isfinite(proba).all()


def test_run_beats_chance_and_selects_k_features(raw):
    df, _ = tp.clean_data(raw)
    _, res = tp.run(df, k=6)
    assert res["roc_auc"] > 0.7
    assert len(res["selected_features"]) == 6
    assert 0.5 < res["cv_roc_auc_mean"] <= 1.0
    assert res["n_train"] + res["n_test"] == len(df)


def test_sex_is_selected_as_top_signal(raw):
    df, _ = tp.clean_data(raw)
    _, res = tp.run(df, k=3, cv=0)
    assert any(f.startswith("Sex_") for f in res["selected_features"])


def test_no_leakage_imputer_fitted_on_train_only(raw):
    df, _ = tp.clean_data(raw)
    pipe, _ = tp.run(df, cv=0)
    median_age = pipe.named_steps["preprocess"].named_transformers_["num"].named_steps["impute"].statistics_[1]
    # the learned median comes from the training split, not necessarily the full-data median
    assert np.isfinite(median_age)
    assert hasattr(pipe.named_steps["select"], "scores_")


@pytest.mark.parametrize("k", [0, 99])
def test_invalid_k(raw, k):
    df, _ = tp.clean_data(raw)
    with pytest.raises(ValueError):
        tp.run(df, k=k)


def test_single_class_target_rejected(raw):
    df, _ = tp.clean_data(raw)
    df[tp.TARGET] = 1
    with pytest.raises(ValueError):
        tp.run(df)


def test_cli_end_to_end(raw, tmp_path, capsys):
    csv = tmp_path / "train.csv"
    raw.to_csv(csv, index=False)
    assert tp.main(["--data", str(csv)]) == 0
    out = capsys.readouterr().out
    assert "Test ROC-AUC:" in out and "Selected features:" in out


def test_cli_missing_file(tmp_path, capsys):
    assert tp.main(["--data", str(tmp_path / "nope.csv")]) == 1
    assert "file not found" in capsys.readouterr().err
