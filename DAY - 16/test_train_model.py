import numpy as np
import pytest

import train_model
from model_registry import load_model


def test_load_data_shapes():
    X, y, names = train_model.load_data()
    assert X.shape == (442, 10)
    assert y.shape == (442,)
    assert len(names) == 10
    assert np.isfinite(X).all()


def test_split_data_sizes_and_determinism():
    X, y, _ = train_model.load_data()
    X_tr, X_te, y_tr, y_te = train_model.split_data(X, y, test_size=0.2)
    assert len(X_tr) + len(X_te) == len(X)
    assert len(X_te) == pytest.approx(0.2 * len(X), abs=1)
    again = train_model.split_data(X, y, test_size=0.2)
    assert np.array_equal(X_te, again[1])


@pytest.mark.parametrize("bad", [0, 1, -0.5, 1.5])
def test_split_data_rejects_bad_test_size(bad):
    X, y, _ = train_model.load_data()
    with pytest.raises(ValueError):
        train_model.split_data(X, y, test_size=bad)


def test_train_and_evaluate_beats_baseline():
    X, y, _ = train_model.load_data()
    X_tr, X_te, y_tr, y_te = train_model.split_data(X, y)
    model = train_model.train(X_tr, y_tr)
    metrics = train_model.evaluate(model, X_te, y_te)
    assert model.n_features_in_ == 10
    assert metrics["r2"] > 0.3  # better than predicting the mean
    assert metrics["rmse"] > 0


def test_run_saves_loadable_model(tmp_path):
    meta = train_model.run(registry_dir=str(tmp_path))
    assert (tmp_path / meta["model_file"]).is_file()
    assert (tmp_path / meta["model_file"].replace(".pkl", ".json")).is_file()

    model, loaded_meta = load_model(train_model.MODEL_NAME, registry_dir=str(tmp_path))
    X, _, names = train_model.load_data()
    assert loaded_meta["parameters"]["feature_names"] == names
    assert model.predict(X[:3]).shape == (3,)
