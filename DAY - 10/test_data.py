"""Tests for loading and splitting text data (no TensorFlow needed)."""

import numpy as np
import pytest

import data


def write_csv(path, rows, header="text,label"):
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return str(path)


@pytest.fixture
def big_csv(tmp_path):
    rows = [f"review number {i} {'great' if i % 2 else 'awful'},{i % 2}" for i in range(100)]
    return write_csv(tmp_path / "reviews.csv", rows)


# ---------- encode_labels ----------
def test_zero_one_labels_become_negative_positive():
    labels, names = data.encode_labels(["1", "0", 1, 0])
    assert labels.tolist() == [1, 0, 1, 0] and names == ["negative", "positive"]


def test_string_labels_are_sorted_alphabetically():
    labels, names = data.encode_labels(["positive", "negative", "positive"])
    assert names == ["negative", "positive"] and labels.tolist() == [1, 0, 1]


def test_other_two_value_labels():
    _, names = data.encode_labels(["spam", "ham"])
    assert names == ["ham", "spam"]


@pytest.mark.parametrize("raw", [["a", "a"], ["a", "b", "c"], ["0", "1", "2"]])
def test_labels_must_be_exactly_two_values(raw):
    with pytest.raises(ValueError, match="exactly 2"):
        data.encode_labels(raw)


# ---------- load_csv ----------
def test_load_csv(tmp_path):
    path = write_csv(tmp_path / "a.csv", ['"Loved it, truly",1', "Hated it,0"])
    texts, labels, names = data.load_csv(path)
    assert texts == ["Loved it, truly", "Hated it"] and labels.tolist() == [1, 0]
    assert names == ["negative", "positive"]


def test_load_csv_custom_columns(tmp_path):
    path = write_csv(tmp_path / "a.csv", ["fine,positive", "bad,negative"], header="review,sentiment")
    texts, labels, names = data.load_csv(path, "review", "sentiment")
    assert names == ["negative", "positive"] and labels.tolist() == [1, 0]


def test_load_csv_skips_incomplete_rows(tmp_path):
    path = write_csv(tmp_path / "a.csv", ["good,1", ",0", "bad,", "awful,0"])
    texts, _, _ = data.load_csv(path)
    assert texts == ["good", "awful"]


def test_load_csv_keeps_multiline_reviews(tmp_path):
    path = write_csv(tmp_path / "a.csv", ['"line one\nline two",1', "short,0"])
    texts, _, _ = data.load_csv(path)
    assert texts[0] == "line one\nline two"


def test_load_csv_missing_column(tmp_path):
    path = write_csv(tmp_path / "a.csv", ["x,1"], header="review,label")
    with pytest.raises(ValueError, match="'text'"):
        data.load_csv(path)


def test_load_csv_no_usable_rows(tmp_path):
    with pytest.raises(ValueError, match="No usable rows"):
        data.load_csv(write_csv(tmp_path / "a.csv", [",", " , "]))


# ---------- splitting ----------
def test_stratified_split_sizes_and_balance():
    texts = [f"t{i}" for i in range(100)]
    labels = np.array([i % 2 for i in range(100)])
    (rest_x, rest_y), (part_x, part_y) = data.stratified_split(texts, labels, 0.2, seed=1)
    assert len(rest_x) == 80 and len(part_x) == 20
    assert part_y.sum() == 10 and rest_y.sum() == 40          # class balance preserved
    assert set(rest_x).isdisjoint(part_x)


@pytest.mark.parametrize("fraction", [0, 1, -0.1, 1.5])
def test_stratified_split_rejects_bad_fraction(fraction):
    with pytest.raises(ValueError):
        data.stratified_split(["a", "b", "c", "d"], [0, 1, 0, 1], fraction)


def test_stratified_split_too_little_data():
    with pytest.raises(ValueError, match="Not enough data"):
        data.stratified_split(["a", "b", "c"], [0, 1, 1], 0.5)


def test_subsample_is_smaller_stratified_and_reproducible():
    texts = [f"t{i}" for i in range(100)]
    labels = np.array([i % 2 for i in range(100)])
    a = data.subsample(texts, labels, 20, seed=3)
    b = data.subsample(texts, labels, 20, seed=3)
    assert len(a[0]) == 20 and a[1].sum() == 10 and a[0] == b[0]
    assert len(data.subsample(texts, labels, 500)[0]) == 100        # n >= len -> everything


# ---------- load_splits (CSV) ----------
def test_load_splits_csv_three_way(big_csv):
    s = data.load_splits(big_csv, val_split=0.2, test_split=0.2, seed=0)
    sizes = [len(s.train[0]), len(s.val[0]), len(s.test[0])]
    assert sizes == [60, 20, 20]
    assert set(s.train[0]).isdisjoint(s.val[0]) and set(s.train[0]).isdisjoint(s.test[0])
    assert set(s.val[0]).isdisjoint(s.test[0])
    for part in (s.train, s.val, s.test):
        assert set(part[1].tolist()) == {0, 1}
    assert s.class_names == ["negative", "positive"] and s.source == big_csv


def test_load_splits_is_reproducible(big_csv):
    a = data.load_splits(big_csv, seed=5)
    b = data.load_splits(big_csv, seed=5)
    c = data.load_splits(big_csv, seed=6)
    assert a.train[0] == b.train[0] and a.train[0] != c.train[0]


def test_load_splits_max_samples(big_csv):
    s = data.load_splits(big_csv, max_samples=40, val_split=0.25, test_split=0.25)
    assert len(s.train[0]) + len(s.val[0]) + len(s.test[0]) == 40


def test_load_splits_rejects_bad_fractions(big_csv):
    with pytest.raises(ValueError):
        data.load_splits(big_csv, val_split=0.6, test_split=0.6)
