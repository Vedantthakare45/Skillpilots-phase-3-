"""Loading text data: the IMDB movie-review dataset, or any CSV with text + label columns."""

import csv
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

Texts = List[str]
Labelled = Tuple[Texts, np.ndarray]


@dataclass
class DataSplits:
    """train / validation / test sets plus the class names (index = label)."""

    train: Labelled
    val: Labelled
    test: Labelled
    class_names: List[str]
    source: str


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_imdb() -> Tuple[Labelled, Labelled]:
    """Download the IMDB reviews with TensorFlow Datasets: 25,000 train + 25,000 test reviews."""
    import tensorflow_datasets as tfds

    train, test = tfds.load("imdb_reviews", split=["train", "test"], batch_size=-1, as_supervised=True)

    def to_python(split) -> Labelled:
        texts, labels = tfds.as_numpy(split)
        return [t.decode("utf-8") for t in texts], np.asarray(labels, dtype=np.int64)

    return to_python(train), to_python(test)


def encode_labels(raw: Sequence) -> Tuple[np.ndarray, List[str]]:
    """Turn two distinct label values (0/1, or any two strings) into 0/1 plus class names.

    0/1 labels become ["negative", "positive"]; otherwise the two values are sorted
    alphabetically, so index 1 is the second one (e.g. "negative" < "positive").
    """
    values = [str(v).strip() for v in raw]
    unique = sorted(set(values))
    if len(unique) != 2:
        raise ValueError(f"Binary sentiment needs exactly 2 distinct labels, found {len(unique)}: {unique[:6]}")
    if set(unique) == {"0", "1"}:
        names = ["negative", "positive"]
    else:
        names = unique
    index = {v: i for i, v in enumerate(unique)}
    return np.asarray([index[v] for v in values], dtype=np.int64), names


def load_csv(path: str, text_col: str = "text", label_col: str = "label") -> Tuple[Texts, np.ndarray, List[str]]:
    """Read a CSV with a text column and a binary label column. Rows with an empty value are skipped."""
    texts: Texts = []
    raw_labels: List[str] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in (text_col, label_col) if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Column(s) {missing} not found in {path}. Columns: {reader.fieldnames}")
        for row in reader:
            text, label = (row[text_col] or "").strip(), (row[label_col] or "").strip()
            if text and label:
                texts.append(text)
                raw_labels.append(label)
    if not texts:
        raise ValueError(f"No usable rows in {path}.")
    labels, class_names = encode_labels(raw_labels)
    return texts, labels, class_names


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def stratified_split(texts: Sequence[str], labels: Sequence[int], fraction: float,
                     seed: int = 42) -> Tuple[Labelled, Labelled]:
    """Split into (rest, part) where `part` holds ~`fraction` of the data, class balance kept."""
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between 0 and 1 (exclusive).")
    try:
        rest_x, part_x, rest_y, part_y = train_test_split(
            list(texts), np.asarray(labels), test_size=fraction, stratify=labels, random_state=seed
        )
    except ValueError as err:
        raise ValueError(f"Not enough data per class for this split: {err}") from err
    return (rest_x, rest_y), (part_x, part_y)


def subsample(texts: Sequence[str], labels: Sequence[int], n: int, seed: int = 42) -> Labelled:
    """Stratified random subset of n items (returns everything if n >= len(texts))."""
    if n >= len(texts):
        return list(texts), np.asarray(labels)
    _, (sub_x, sub_y) = stratified_split(texts, labels, n / len(texts), seed)
    return sub_x, sub_y


def load_splits(csv_path: Optional[str] = None, text_col: str = "text", label_col: str = "label",
                val_split: float = 0.2, test_split: float = 0.15,
                max_samples: Optional[int] = None, seed: int = 42) -> DataSplits:
    """Return train/val/test sets.

    IMDB (default): the official 25k test set is kept as the test set and
    `val_split` of the official train set becomes the validation set.
    CSV: a stratified split using `val_split` and `test_split` of all rows.
    `max_samples` limits the size of each pool (handy for quick experiments).
    """
    if csv_path is None:
        (train_x, train_y), (test_x, test_y) = load_imdb()
        if max_samples:
            train_x, train_y = subsample(train_x, train_y, max_samples, seed)
            test_x, test_y = subsample(test_x, test_y, max_samples, seed)
        train, val = stratified_split(train_x, train_y, val_split, seed)
        return DataSplits(train, val, (test_x, test_y), ["negative", "positive"], "IMDB (tensorflow_datasets)")

    texts, labels, class_names = load_csv(csv_path, text_col, label_col)
    if max_samples:
        texts, labels = subsample(texts, labels, max_samples, seed)
    if not 0 < val_split + test_split < 1:
        raise ValueError("val_split + test_split must be between 0 and 1.")
    train, holdout = stratified_split(texts, labels, val_split + test_split, seed)
    val, test = stratified_split(holdout[0], holdout[1], test_split / (val_split + test_split), seed)
    # stratified_split returns (rest, part): rest = validation, part = test
    return DataSplits(train, val, test, class_names, csv_path)
