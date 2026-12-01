"""Tests for the CLI, report, export, predictor and model.

Tests named test_real_* build a real Keras model and need a working TensorFlow install.
"""

import json
import os

import numpy as np
import pytest

import report
import train
from export import CONFIG_FILE, MODEL_FILE, TOKENIZER_FILE, save_artifacts
from predict import SentimentPredictor, read_lines
from tokenizer import TextTokenizer

NAMES = ["negative", "positive"]


# ---------- CLI ----------
def test_cli_defaults():
    a = train.parse_args([])
    assert a.csv is None and a.vocab_size == 20000 and a.max_len == 256
    assert a.padding == "post" and a.bidirectional is False and a.patience == 2
    assert a.tokenizer_backend == "auto"
    assert a.output_dir.replace("\\", "/") == "outputs/lstm_sentiment"


def test_cli_custom_values():
    a = train.parse_args(["--csv", "r.csv", "--text-col", "review", "--label-col", "stars",
                          "--bidirectional", "--lstm-units", "32", "--max-len", "100",
                          "--tokenizer-backend", "python", "--padding", "pre"])
    assert a.csv == "r.csv" and a.text_col == "review" and a.bidirectional is True
    assert a.lstm_units == 32 and a.max_len == 100 and a.padding == "pre"


def test_cli_rejects_invalid_choices():
    for bad in (["--padding", "middle"], ["--tokenizer-backend", "nltk"]):
        with pytest.raises(SystemExit):
            train.parse_args(bad)


# ---------- report ----------
def test_compute_metrics_known_values():
    m = report.compute_metrics([0, 0, 1, 1, 1], [0, 1, 1, 1, 0], NAMES)
    assert m["accuracy"] == pytest.approx(0.6)
    neg, pos = m["per_class"]
    assert neg["precision"] == pytest.approx(0.5) and neg["recall"] == pytest.approx(0.5)
    assert pos["precision"] == pytest.approx(2 / 3) and pos["recall"] == pytest.approx(2 / 3)
    assert m["confusion_matrix"] == [[1, 1], [1, 2]]
    assert neg["support"] == 2 and pos["support"] == 3


def test_compute_metrics_when_one_class_is_never_predicted():
    m = report.compute_metrics([0, 1, 1], [1, 1, 1], NAMES)
    assert m["per_class"][0]["precision"] == 0.0 and m["per_class"][0]["recall"] == 0.0


HISTORY = {"loss": [0.69, 0.5, 0.4, 0.38], "val_loss": [0.68, 0.5, 0.45, 0.47],
           "accuracy": [0.55, 0.75, 0.82, 0.85], "val_accuracy": [0.6, 0.76, 0.8, 0.79]}
CONFIG = {"patience": 2, "source": "IMDB", "tokenizer_backend": "tf_text", "max_len": 256,
          "padding": "post", "embed_dim": 128, "bidirectional": False, "lstm_units": 64,
          "dropout": 0.3, "lr": 0.001, "batch_size": 64, "seed": 42, "deterministic": False,
          "class_names": NAMES}


def test_report_markdown_has_all_sections_and_values():
    metrics = report.compute_metrics([0, 1, 1, 0], [0, 1, 0, 0], NAMES)
    md = report.build_report_markdown(CONFIG, metrics, 0.45, {"train": 20000, "val": 5000, "test": 25000},
                                      {"total": 2_600_000}, 20000, 4, 3, 90.0, HISTORY)
    for text in ("Performance Report", "Accuracy | 75.00%", "0.4500", "ran 4 epochs, best epoch 3",
                 "80.00%", "20000 train", "LSTM(64)", "2,600,000", "tf_text",
                 "![Confusion matrix](confusion_matrix.png)"):
        assert text in md, text


def test_report_describes_bidirectional_model():
    metrics = report.compute_metrics([0, 1], [0, 1], NAMES)
    md = report.build_report_markdown({**CONFIG, "bidirectional": True}, metrics, 0.3,
                                      {"train": 1, "val": 1, "test": 1}, {"total": 1}, 10, 4, 3, 1.0, HISTORY)
    assert "Bidirectional LSTM(64)" in md


def test_write_report_creates_files(tmp_path):
    metrics = report.compute_metrics([0, 1, 1, 0], [0, 1, 0, 0], NAMES)
    path = report.write_report(str(tmp_path / "out"), CONFIG, metrics, 0.45,
                               {"train": 4, "val": 2, "test": 4}, {"total": 100, "trainable": 100},
                               50, HISTORY, 12.0)
    assert path.endswith("report.md")
    for f in ("report.md", "training_curves.png", "confusion_matrix.png"):
        assert os.path.getsize(tmp_path / "out" / f) > 100


# ---------- export ----------
class FakeModel:
    """Stands in for a Keras model: saves bytes, predicts a probability from the first token id."""

    def save(self, path):
        with open(path, "wb") as f:
            f.write(b"x" * 4096)

    def predict(self, ids, verbose=0):
        return (ids[:, :1] % 2).astype("float32") * 0.9 + 0.05        # odd first id -> 0.95, else 0.05


def make_tokenizer():
    return TextTokenizer(vocab_size=10, max_len=4, backend="python").fit(["good good bad", "bad movie"])


def test_save_artifacts_writes_model_tokenizer_and_config(tmp_path):
    out = save_artifacts(FakeModel(), make_tokenizer(), str(tmp_path / "m"), CONFIG)
    assert os.path.exists(out["model_path"]) and out["size_mb"] > 0
    for name in (MODEL_FILE, TOKENIZER_FILE, CONFIG_FILE):
        assert os.path.exists(tmp_path / "m" / name)
    assert json.load(open(tmp_path / "m" / CONFIG_FILE))["class_names"] == NAMES
    reloaded = TextTokenizer.load(str(tmp_path / "m" / TOKENIZER_FILE), backend="python")
    np.testing.assert_array_equal(reloaded.encode(["good bad"]), make_tokenizer().encode(["good bad"]))


# ---------- predictor ----------
def make_predictor(**kwargs):
    return SentimentPredictor(FakeModel(), make_tokenizer(), NAMES, **kwargs)


def test_predict_labels_confidence_and_probability():
    # FakeModel calls a text positive when the id of its first word is odd.
    tok = make_tokenizer()
    texts = ["bad movie", "good", "unknownword"]
    first_ids = tok.encode(texts)[:, 0]
    results = make_predictor().predict(texts)
    assert len(results) == 3
    for r, first in zip(results, first_ids):
        expected_positive = first % 2 == 1
        assert r["label"] == ("positive" if expected_positive else "negative")
        assert r["positive_probability"] == pytest.approx(0.95 if expected_positive else 0.05)
        assert r["confidence"] == pytest.approx(0.95)               # confident either way
    assert results[0]["text"] == "bad movie"


def test_predict_threshold_changes_the_label():
    texts = ["bad movie"]
    p = make_predictor().predict_proba(texts)[0]
    strict = make_predictor(threshold=min(p + 0.01, 0.99)).predict(texts)[0]
    lenient = make_predictor(threshold=max(p - 0.01, 0.01)).predict(texts)[0]
    assert strict["label"] == "negative" and lenient["label"] == "positive"


def test_predict_empty_list():
    assert make_predictor().predict([]) == []


def test_predictor_needs_two_class_names():
    with pytest.raises(ValueError):
        SentimentPredictor(FakeModel(), make_tokenizer(), ["a", "b", "c"])


def test_load_reports_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        SentimentPredictor.load(str(tmp_path))


def test_read_lines_skips_blank_lines(tmp_path):
    f = tmp_path / "r.txt"
    f.write_text("first review\n\n  second review  \n", encoding="utf-8")
    assert read_lines(str(f)) == ["first review", "second review"]


# ---------- real TensorFlow tests ----------
def test_real_model_shapes_and_masking():
    pytest.importorskip("tensorflow")
    from model import build_lstm_model, count_params

    for bidirectional in (False, True):
        model = build_lstm_model(vocab_size=500, max_len=32, embed_dim=16, lstm_units=8,
                                 bidirectional=bidirectional)
        out = model.predict(np.random.randint(0, 500, (4, 32)), verbose=0)
        assert out.shape == (4, 1) and ((out >= 0) & (out <= 1)).all()
        trainable, total = count_params(model)
        assert trainable == total > 500 * 16


def test_real_padding_length_does_not_change_prediction():
    """Padding is masked, so the same review gives the same output at max_len 20 and 30."""
    pytest.importorskip("tensorflow")
    from model import build_lstm_model

    short = build_lstm_model(vocab_size=100, max_len=20, embed_dim=8, lstm_units=4)
    long = build_lstm_model(vocab_size=100, max_len=30, embed_dim=8, lstm_units=4)
    long.set_weights(short.get_weights())
    review = [5, 7, 9]
    np.testing.assert_allclose(
        short.predict(np.array([review + [0] * 17]), verbose=0),
        long.predict(np.array([review + [0] * 27]), verbose=0), atol=1e-5)
