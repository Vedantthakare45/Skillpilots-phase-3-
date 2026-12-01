"""Classify images with a model trained by train.py.

Usage:
    python predict.py --model-dir outputs/mobilenet_v2_tl0 photo1.jpg photo2.png --top 3
"""

import argparse
import json
import os
from typing import List, Sequence, Tuple

import numpy as np
from tensorflow import keras

from data import load_image
from model import get_preprocess_fn


def top_k(probs: np.ndarray, class_names: Sequence[str], k: int = 3) -> List[Tuple[str, float]]:
    """The k most likely (class name, probability) pairs, best first."""
    k = max(1, min(k, len(class_names)))
    idx = np.argsort(probs)[::-1][:k]
    return [(class_names[i], float(probs[i])) for i in idx]


def main() -> None:
    p = argparse.ArgumentParser(description="Classify images with a trained model.")
    p.add_argument("images", nargs="+", help="one or more image files")
    p.add_argument("--model-dir", required=True, help="output folder written by train.py")
    p.add_argument("--top", type=int, default=3)
    args = p.parse_args()

    model_path = os.path.join(args.model_dir, "final_model.keras")
    if not os.path.exists(model_path):
        raise SystemExit(f"error: {model_path} not found. Run train.py first.")
    with open(os.path.join(args.model_dir, "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(args.model_dir, "class_names.json")) as f:
        class_names = json.load(f)

    model = keras.models.load_model(model_path)
    preprocess = get_preprocess_fn(config["base_model"])   # same preprocessing as training
    size = (config["img_size"], config["img_size"])

    for path in args.images:
        if not os.path.exists(path):
            print(f"{path}: file not found")
            continue
        batch = preprocess(load_image(path, size).numpy()[np.newaxis, ...])
        probs = model.predict(batch, verbose=0)[0]
        print(f"\n{path}")
        for name, prob in top_k(probs, class_names, args.top):
            print(f"  {name:<20s} {prob:6.1%}")


if __name__ == "__main__":
    main()
