"""Data loading for a folder-per-class image dataset, with lazy tf.data pipelines.

Expected layout (class names come from the folder names):

    my_dataset/
        cats/   img1.jpg  img2.jpg ...
        dogs/   ...
        birds/  ...

Images are read from disk batch by batch (never all loaded into memory), split
into stratified train / validation / test sets, optionally augmented (training
set only) and finally passed through the base model's own preprocessing.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".gif")
ImgSize = Tuple[int, int]
Split = Tuple[List[str], List[int]]


# --------------------------------------------------------------------------- #
# Finding and splitting files (pure Python, no TensorFlow involved)
# --------------------------------------------------------------------------- #
def find_images(data_dir: str) -> Tuple[List[str], List[int], List[str]]:
    """Scan `data_dir` and return (file paths, integer labels, class names).

    Class names are the sorted sub-folder names; images are searched recursively.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir}")

    class_names = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if len(class_names) < 2:
        raise ValueError(
            f"Need at least 2 class sub-folders in {data_dir}, found {len(class_names)}."
        )

    paths: List[str] = []
    labels: List[int] = []
    for index, name in enumerate(class_names):
        files = sorted(
            str(f) for f in (root / name).rglob("*")
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise ValueError(f"Class folder '{name}' contains no images ({', '.join(IMAGE_EXTENSIONS)}).")
        paths.extend(files)
        labels.extend([index] * len(files))
    return paths, labels, class_names


def split_dataset(
    paths: Sequence[str],
    labels: Sequence[int],
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
) -> Dict[str, Split]:
    """Stratified split into {"train", "val", "test"} (every class in every split)."""
    if not (0 < val_split < 1 and 0 < test_split < 1 and val_split + test_split < 1):
        raise ValueError("val_split and test_split must be in (0, 1) and sum to less than 1.")

    holdout = val_split + test_split
    try:
        p_train, p_hold, l_train, l_hold = train_test_split(
            list(paths), list(labels), test_size=holdout, stratify=labels, random_state=seed
        )
        p_val, p_test, l_val, l_test = train_test_split(
            p_hold, l_hold, test_size=test_split / holdout, stratify=l_hold, random_state=seed
        )
    except ValueError as err:
        raise ValueError(
            "Dataset is too small to split with these fractions (each class needs several "
            f"images per split). Add images or lower --val-split/--test-split. ({err})"
        ) from err
    return {"train": (p_train, l_train), "val": (p_val, l_val), "test": (p_test, l_test)}


# --------------------------------------------------------------------------- #
# tf.data pipeline
# --------------------------------------------------------------------------- #
def build_augmentation(rotation: float = 0.1, zoom: float = 0.15, contrast: float = 0.15,
                       seed: Optional[int] = None) -> keras.Sequential:
    """Keras augmentation layers (flip, rotation, zoom, contrast). Active only when training=True.

    They expect raw pixel values (0-255), so they run BEFORE model-specific preprocessing.
    """
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomRotation(rotation, seed=seed),
            layers.RandomZoom(zoom, seed=seed),
            layers.RandomContrast(contrast, seed=seed),
        ],
        name="augmentation",
    )


def load_image(path, img_size: ImgSize) -> "tf.Tensor":
    """Read an image file and return a float32 tensor (H, W, 3) with values in [0, 255]."""
    image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    image = tf.image.resize(image, img_size)
    image.set_shape((img_size[0], img_size[1], 3))
    return image


def make_dataset(
    paths: Sequence[str],
    labels: Sequence[int],
    img_size: ImgSize,
    batch_size: int,
    preprocess_fn: Callable,
    augmenter: Optional[keras.Sequential] = None,
    shuffle: bool = False,
    seed: int = 42,
) -> "tf.data.Dataset":
    """File paths -> batches of (preprocessed images, integer labels), read lazily from disk."""
    ds = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: (load_image(p, img_size), y), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    if augmenter is not None:
        ds = ds.map(lambda x, y: (augmenter(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(lambda x, y: (preprocess_fn(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


@dataclass
class DataBundle:
    """Everything train.py needs from the data layer."""

    train_ds: "tf.data.Dataset"
    val_ds: "tf.data.Dataset"
    test_ds: "tf.data.Dataset"
    class_names: List[str]
    sizes: Dict[str, int]


def make_datasets(
    data_dir: str,
    img_size: ImgSize,
    batch_size: int,
    preprocess_fn: Callable,
    val_split: float = 0.15,
    test_split: float = 0.15,
    augment: bool = True,
    seed: int = 42,
) -> DataBundle:
    """Build train/val/test datasets from a folder-per-class directory.

    Only the training set is shuffled and augmented; validation and test sets are
    deterministic so evaluation is repeatable.
    """
    paths, labels, class_names = find_images(data_dir)
    splits = split_dataset(paths, labels, val_split, test_split, seed)
    augmenter = build_augmentation(seed=seed) if augment else None

    def build(name: str, train: bool) -> "tf.data.Dataset":
        p, y = splits[name]
        return make_dataset(p, y, img_size, batch_size, preprocess_fn,
                            augmenter=augmenter if train else None, shuffle=train, seed=seed)

    return DataBundle(
        train_ds=build("train", True),
        val_ds=build("val", False),
        test_ds=build("test", False),
        class_names=class_names,
        sizes={name: len(splits[name][0]) for name in splits},
    )
