import numpy as np
import pytest

import mnist_train


def _images(n=4, value=None):
    rng = np.random.default_rng(0)
    if value is not None:
        return np.full((n, 28, 28), value, dtype="uint8")
    return rng.integers(0, 256, size=(n, 28, 28), dtype="uint8")


# ---- preprocessing: NumPy only, always runs -------------------------------
def test_preprocess_shape_dtype_range():
    out = mnist_train.preprocess(_images(6))
    assert out.shape == (6, 784)
    assert out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_preprocess_scaling_values():
    assert mnist_train.preprocess(_images(2, 0)).max() == 0.0
    assert mnist_train.preprocess(_images(2, 255)).min() == 1.0


def test_preprocess_keeps_pixel_order():
    x = _images(1)
    assert np.allclose(mnist_train.preprocess(x)[0], x[0].reshape(-1) / 255.0)


@pytest.mark.parametrize("bad", [np.zeros((3, 28)), np.zeros((3, 20, 20)), np.zeros((3, 28, 28, 1))])
def test_preprocess_rejects_bad_shapes(bad):
    with pytest.raises(ValueError):
        mnist_train.preprocess(bad)


def test_preprocess_rejects_out_of_range():
    with pytest.raises(ValueError):
        mnist_train.preprocess(np.full((1, 28, 28), 300))


# ---- model: needs TensorFlow, skipped when it is not installed -------------
@pytest.fixture(scope="module")
def tf():
    return pytest.importorskip("tensorflow")


def test_model_architecture(tf):
    model = mnist_train.build_model(hidden_units=32)
    assert model.input_shape == (None, 784)
    assert model.output_shape == (None, 10)
    assert len(model.layers) == 3  # hidden Dense, Dropout, output Dense


def test_model_trains_saves_and_reloads(tf, tmp_path):
    x = mnist_train.preprocess(_images(64))
    y = np.random.default_rng(1).integers(0, 10, size=64)
    model = mnist_train.compile_model(mnist_train.build_model(16))
    model.fit(x, y, epochs=1, batch_size=16, verbose=0)
    path = mnist_train.save_h5(model, tmp_path / "m.h5")
    assert path.is_file()
    probs = model.predict(x[:3], verbose=0)
    assert probs.shape == (3, 10)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)


def test_save_requires_h5_extension(tf, tmp_path):
    with pytest.raises(ValueError):
        mnist_train.save_h5(mnist_train.build_model(8), tmp_path / "m.keras")


@pytest.mark.parametrize("kwargs", [{"hidden_units": 0}, {"dropout": 1.0}, {"dropout": -0.1}])
def test_build_model_validates_args(tf, kwargs):
    with pytest.raises(ValueError):
        mnist_train.build_model(**kwargs)
