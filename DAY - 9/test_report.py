"""Tests for the performance report (metrics, plots, Markdown). No TensorFlow needed."""

import json
import os

import numpy as np
import pytest

import report
from export import export_model
from predict import top_k

NAMES = ["cat", "dog", "bird"]


def test_compute_metrics_known_values():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    m = report.compute_metrics(y_true, y_pred, NAMES)
    assert m["accuracy"] == pytest.approx(4 / 6)
    cat, dog, bird = m["per_class"]
    assert cat["precision"] == pytest.approx(0.5) and cat["recall"] == pytest.approx(0.5)
    assert dog["precision"] == pytest.approx(2 / 3) and dog["recall"] == pytest.approx(1.0)
    assert bird["precision"] == pytest.approx(1.0) and bird["recall"] == pytest.approx(0.5)
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert sum(c["support"] for c in m["per_class"]) == 6
    assert 0 < m["macro_f1"] <= 1 and 0 < m["weighted_f1"] <= 1


def test_compute_metrics_handles_class_missing_from_predictions():
    m = report.compute_metrics([0, 1, 2], [0, 1, 1], NAMES)      # nothing predicted as 'bird'
    assert m["per_class"][2]["precision"] == 0.0 and m["per_class"][2]["recall"] == 0.0


def test_compute_metrics_perfect():
    m = report.compute_metrics([0, 1, 2, 2], [0, 1, 2, 2], NAMES)
    assert m["accuracy"] == 1.0 and m["macro_f1"] == pytest.approx(1.0)


@pytest.mark.parametrize("normalize", [True, False])
def test_confusion_matrix_plot(tmp_path, normalize):
    path = str(tmp_path / "cm.png")
    report.plot_confusion_matrix([[3, 1, 0], [0, 4, 0], [0, 0, 0]], NAMES, path, normalize)  # empty row ok
    assert os.path.getsize(path) > 3000


def test_training_curves_plot_with_and_without_phase_marker(tmp_path):
    hist = {"loss": [1, .8, .6, .5], "val_loss": [1.1, .9, .7, .7],
            "accuracy": [.5, .6, .7, .8], "val_accuracy": [.4, .55, .65, .7]}
    for boundary in (None, 2):
        path = str(tmp_path / f"c{boundary}.png")
        report.plot_training_curves(hist, path, boundary)
        assert os.path.getsize(path) > 3000


def _config(n=30):
    return {"base_model": "mobilenet_v2", "weights": "imagenet", "trainable_layers": n, "img_size": 224,
            "augment": True, "lr": 0.001, "finetune_lr": 1e-5, "seed": 42, "deterministic": False,
            "class_names": NAMES}


def _markdown(config):
    metrics = report.compute_metrics([0, 1, 2, 2], [0, 1, 2, 1], NAMES)
    return report.build_report_markdown(config, metrics, 0.42, {"train": 70, "val": 15, "test": 15},
                                        {"trainable": 1_000, "total": 4_000}, 125.0,
                                        {"head": 6, "finetune": 4}, model_size_mb=12.3)


def test_markdown_contains_all_sections_and_values():
    md = _markdown(_config())
    for text in ("Transfer Learning Performance Report", "mobilenet_v2", "last 30", "70 train",
                 "cat, dog, bird", "4,000 total", "25.0%", "Accuracy | 75.00%", "0.4200", "12.3 MB",
                 "head: 6, fine-tuning: 4", "![Confusion matrix](confusion_matrix.png)"):
        assert text in md, text
    assert "| dog |" in md and "| bird |" in md


def test_markdown_describes_frozen_and_all_layers():
    assert "none (base frozen" in _markdown(_config(0))
    assert "| Trainable base layers | all |" in _markdown(_config(-1))


def test_write_report_creates_files(tmp_path):
    metrics = report.compute_metrics([0, 1, 2, 2], [0, 1, 2, 1], NAMES)
    hist = {"loss": [1, .5], "val_loss": [1, .6], "accuracy": [.5, .8], "val_accuracy": [.4, .7]}
    path = report.write_report(str(tmp_path / "out"), _config(), metrics, 0.4,
                               {"train": 7, "val": 2, "test": 4}, {"trainable": 10, "total": 100},
                               60.0, hist, {"head": 2, "finetune": 0}, None)
    assert path.endswith("report.md")
    for f in ("report.md", "training_curves.png", "confusion_matrix.png"):
        assert os.path.getsize(tmp_path / "out" / f) > 100


def test_export_model_writes_artifacts(tmp_path):
    class FakeModel:
        def save(self, path):
            with open(path, "wb") as f:
                f.write(b"x" * 2048)

        def export(self, path):
            os.makedirs(path, exist_ok=True)

    out = export_model(FakeModel(), str(tmp_path / "m"), NAMES, _config(), saved_model=True)
    assert os.path.exists(out["model_path"]) and out["size_mb"] > 0
    assert json.load(open(tmp_path / "m" / "class_names.json")) == NAMES
    assert json.load(open(tmp_path / "m" / "config.json"))["base_model"] == "mobilenet_v2"
    assert os.path.isdir(out["saved_model_path"])


def test_top_k_orders_and_clamps():
    probs = np.array([0.1, 0.7, 0.2])
    assert [n for n, _ in top_k(probs, NAMES, 2)] == ["dog", "bird"]
    assert len(top_k(probs, NAMES, 99)) == 3 and len(top_k(probs, NAMES, 0)) == 1
