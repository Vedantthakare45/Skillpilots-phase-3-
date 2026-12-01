"""Reusable inference: load the saved model + tokenizer and score new reviews.

As a library:
    from predict import SentimentPredictor
    predictor = SentimentPredictor.load("outputs/lstm_sentiment")
    predictor.predict(["A wonderful, moving film.", "Dull and far too long."])

From the command line:
    python predict.py --model-dir outputs/lstm_sentiment "I loved it" "What a waste of time"
    python predict.py --model-dir outputs/lstm_sentiment --file reviews.txt     # one review per line
"""

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from tensorflow import keras

from export import CONFIG_FILE, MODEL_FILE, TOKENIZER_FILE
from tokenizer import TextTokenizer


class SentimentPredictor:
    """Scores raw review texts with a trained model and its matching tokenizer."""

    def __init__(self, model, tokenizer: TextTokenizer, class_names: Sequence[str],
                 threshold: float = 0.5) -> None:
        if len(class_names) != 2:
            raise ValueError("SentimentPredictor needs exactly two class names (negative, positive).")
        self.model = model
        self.tokenizer = tokenizer
        self.class_names = list(class_names)
        self.threshold = threshold

    @classmethod
    def load(cls, model_dir: str, backend: str = "auto", threshold: float = 0.5) -> "SentimentPredictor":
        """Load model.keras, tokenizer.json and config.json written by train.py."""
        paths = {name: os.path.join(model_dir, name) for name in (MODEL_FILE, TOKENIZER_FILE, CONFIG_FILE)}
        for name, path in paths.items():
            if not os.path.exists(path):
                raise FileNotFoundError(f"{path} not found. Run train.py first (or check --model-dir).")
        with open(paths[CONFIG_FILE], encoding="utf-8") as f:
            config = json.load(f)
        return cls(keras.models.load_model(paths[MODEL_FILE]),
                   TextTokenizer.load(paths[TOKENIZER_FILE], backend=backend),
                   config["class_names"], threshold)

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Probability that each text is positive (class index 1), shape (len(texts),)."""
        if len(texts) == 0:
            return np.zeros(0)
        return np.asarray(self.model.predict(self.tokenizer.encode(texts), verbose=0)).reshape(-1)

    def predict(self, texts: Sequence[str]) -> List[Dict[str, Any]]:
        """For each text: predicted label, its confidence and the positive-class probability."""
        results = []
        for text, p in zip(texts, self.predict_proba(texts)):
            positive = bool(p >= self.threshold)
            results.append({
                "text": text,
                "label": self.class_names[int(positive)],
                "confidence": float(p if positive else 1 - p),
                "positive_probability": float(p),
            })
        return results


def read_lines(path: str) -> List[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description="Predict sentiment with a trained LSTM model.")
    p.add_argument("texts", nargs="*", help="reviews to classify")
    p.add_argument("--file", default=None, help="text file with one review per line")
    p.add_argument("--model-dir", default=os.path.join("outputs", "lstm_sentiment"))
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()

    texts = list(args.texts) + (read_lines(args.file) if args.file else [])
    if not texts:
        raise SystemExit("error: give some text, or --file reviews.txt")

    predictor = SentimentPredictor.load(args.model_dir, threshold=args.threshold)
    for r in predictor.predict(texts):
        snippet = r["text"] if len(r["text"]) <= 70 else r["text"][:67] + "..."
        print(f"{r['label']:<9s} {r['confidence']:6.1%}   {snippet}")


if __name__ == "__main__":
    main()
