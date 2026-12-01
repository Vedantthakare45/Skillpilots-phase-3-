"""Tests for data loading, the trainable-layers logic and the CLI.

Tests named test_real_* build real Keras models / tf.data pipelines and need a
working TensorFlow install (no weights are downloaded: they use weights="none").
"""

import random

import pytest

import data
import model
import train
from make_sample_dataset import draw_shape


# ---------- helpers ----------
@pytest.fixture
def dataset_dir(tmp_path):
    """3 classes x 20 small images, folder-per-class."""
    rng = random.Random(0)
    for shape in ("circle", "square", "triangle"):
        folder = tmp_path / shape
        folder.mkdir()
        for i in range(20):
            draw_shape(shape, 32, rng).save(folder / f"{i}.png")
    return str(tmp_path)


class Layer:
    def __init__(self):
        self.trainable = True


class BatchNormalization(Layer):
    pass


class FakeBase:
    """Stand-in for a Keras model: conv, BN, conv, BN, ... (10 layers)."""

    def __init__(self, n: int = 10):
        self.layers = [BatchNormalization() if i % 2 else Layer() for i in range(n)]
        self.trainable = True


def trainable_flags(base):
    return [layer.trainable for layer in base.layers]


# ---------- find_images ----------
def test_find_images_returns_paths_labels_and_sorted_class_names(dataset_dir):
    paths, labels, names = data.find_images(dataset_dir)
    assert names == ["circle", "square", "triangle"]
    assert len(paths) == len(labels) == 60
    assert sorted(set(labels)) == [0, 1, 2]
    assert all(names[l] in p for p, l in zip(paths, labels))


def test_find_images_missing_folder():
    with pytest.raises(FileNotFoundError):
        data.find_images("/no/such/folder")


def test_find_images_needs_two_classes(tmp_path):
    (tmp_path / "only").mkdir()
    with pytest.raises(ValueError, match="at least 2"):
        data.find_images(str(tmp_path))


def test_find_images_rejects_empty_class(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    draw_shape("circle", 16, random.Random(0)).save(tmp_path / "a" / "x.png")
    with pytest.raises(ValueError, match="'b'"):
        data.find_images(str(tmp_path))


def test_find_images_ignores_non_images(dataset_dir, tmp_path):
    (tmp_path / "circle" / "notes.txt").write_text("hi")
    paths, _, _ = data.find_images(dataset_dir)
    assert not any(p.endswith(".txt") for p in paths)


# ---------- split_dataset ----------
def test_split_is_disjoint_stratified_and_complete(dataset_dir):
    paths, labels, _ = data.find_images(dataset_dir)
    s = data.split_dataset(paths, labels, val_split=0.2, test_split=0.2, seed=1)
    sets = {k: set(v[0]) for k, v in s.items()}
    assert sets["train"].isdisjoint(sets["val"]) and sets["train"].isdisjoint(sets["test"])
    assert sets["val"].isdisjoint(sets["test"])
    assert sum(len(v) for v in sets.values()) == 60
    for name, (_, y) in s.items():
        assert set(y) == {0, 1, 2}, f"every class must appear in {name}"
    assert len(s["train"][0]) == 36 and len(s["val"][0]) == 12 and len(s["test"][0]) == 12


def test_split_is_reproducible_and_seed_dependent(dataset_dir):
    paths, labels, _ = data.find_images(dataset_dir)
    a = data.split_dataset(paths, labels, seed=5)
    b = data.split_dataset(paths, labels, seed=5)
    c = data.split_dataset(paths, labels, seed=6)
    assert a == b and a != c


@pytest.mark.parametrize("val,test", [(0, 0.2), (0.2, 0), (0.6, 0.6), (1.0, 0.1)])
def test_split_rejects_bad_fractions(dataset_dir, val, test):
    paths, labels, _ = data.find_images(dataset_dir)
    with pytest.raises(ValueError):
        data.split_dataset(paths, labels, val, test)


def test_split_rejects_dataset_too_small():
    with pytest.raises(ValueError, match="too small"):
        data.split_dataset(["a", "b", "c", "d"], [0, 0, 1, 1], 0.3, 0.3)


# ---------- set_trainable_layers ----------
def test_zero_freezes_everything():
    base = FakeBase()
    assert model.set_trainable_layers(base, 0) == 0
    assert base.trainable is False


def test_positive_n_unfreezes_last_n_layers_except_batchnorm():
    base = FakeBase(10)
    count = model.set_trainable_layers(base, 4)   # layers 6..9; BN are odd indices -> 7 and 9
    assert base.trainable is True
    assert trainable_flags(base) == [False] * 6 + [True, False, True, False]
    assert count == 2


def test_minus_one_unfreezes_all_but_batchnorm():
    base = FakeBase(10)
    model.set_trainable_layers(base, -1)
    assert trainable_flags(base) == [True, False] * 5


def test_n_larger_than_layer_count_unfreezes_everything():
    base = FakeBase(10)
    model.set_trainable_layers(base, 999)
    assert trainable_flags(base) == [True, False] * 5


def test_changing_n_refreezes_previously_trainable_layers():
    base = FakeBase(10)
    model.set_trainable_layers(base, -1)
    model.set_trainable_layers(base, 2)
    assert trainable_flags(base) == [False] * 8 + [True, False]


def test_invalid_n_rejected():
    with pytest.raises(ValueError):
        model.set_trainable_layers(FakeBase(), -2)


# ---------- base-model registry ----------
def test_supported_base_models():
    assert {"mobilenet_v2", "resnet50", "efficientnet_b0"} <= set(model.BASE_MODELS)


def test_unknown_base_model_rejected():
    with pytest.raises(ValueError, match="Unknown base model"):
        model.get_preprocess_fn("alexnet")
    with pytest.raises(ValueError, match="Unknown base model"):
        model.build_transfer_model("alexnet", 3)


# ---------- CLI ----------
def test_cli_defaults():
    a = train.parse_args(["--data-dir", "d"])
    assert a.base_model == "mobilenet_v2" and a.trainable_layers == 0
    assert a.augment is True and a.weights == "imagenet" and a.img_size == 224
    assert a.output_dir.replace("\\", "/") == "outputs/mobilenet_v2_tl0"


def test_cli_trainable_layers_and_base_model():
    a = train.parse_args(["--data-dir", "d", "--base-model", "resnet50", "--trainable-layers", "30"])
    assert a.base_model == "resnet50" and a.trainable_layers == 30
    assert a.output_dir.replace("\\", "/") == "outputs/resnet50_tl30"
    assert train.parse_args(["--data-dir", "d", "--trainable-layers", "-1"]).trainable_layers == -1


def test_cli_rejects_invalid_values():
    for bad in (["--trainable-layers", "-5"], ["--base-model", "alexnet"], []):
        with pytest.raises(SystemExit):
            train.parse_args(bad if "--data-dir" in bad or not bad else ["--data-dir", "d"] + bad)


def test_cli_no_augment_flag():
    assert train.parse_args(["--data-dir", "d", "--no-augment"]).augment is False


# ---------- real TensorFlow tests ----------
def test_real_model_output_shape_and_param_counts():
    pytest.importorskip("tensorflow")
    counts = {}
    for n in (0, 20, -1):
        m, base = model.build_transfer_model("mobilenet_v2", 3, (96, 96), trainable_layers=n,
                                             weights="none")
        assert m.output_shape == (None, 3)
        counts[n] = model.count_params(m)[0]
    assert counts[0] < counts[20] < counts[-1]       # more unfrozen layers -> more trainable params


def test_real_pipeline_batch_shapes_and_splits(dataset_dir):
    tf = pytest.importorskip("tensorflow")
    b = data.make_datasets(dataset_dir, (64, 64), 8, model.get_preprocess_fn("mobilenet_v2"),
                           val_split=0.2, test_split=0.2)
    images, labels = next(iter(b.train_ds))
    assert images.shape[1:] == (64, 64, 3) and images.dtype == tf.float32
    assert float(tf.reduce_max(images)) <= 1.0 and float(tf.reduce_min(images)) >= -1.0
    assert sum(b.sizes.values()) == 60 and b.class_names == ["circle", "square", "triangle"]
    for x, _ in b.test_ds:                            # test set is deterministic, not augmented
        assert x.shape[1:] == (64, 64, 3)
        break
