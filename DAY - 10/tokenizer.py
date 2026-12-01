"""Text preprocessing for the LSTM: tokenization (TensorFlow Text), vocabulary, padding.

`TextTokenizer` is reusable and picklable as plain JSON:

    tok = TextTokenizer(vocab_size=20000, max_len=256).fit(train_texts)
    X = tok.encode(["a great movie", "boring and slow"])   # int32 array (2, 256)
    tok.save("tokenizer.json");  tok = TextTokenizer.load("tokenizer.json")

Pipeline for each review:  strip HTML tags -> lowercase -> keep only a-z, 0-9 and
apostrophes -> split on whitespace (tf_text.WhitespaceTokenizer) -> map words to ids
(0 = padding, 1 = unknown) -> pad / truncate to `max_len`.

Note: this normalisation is designed for English text; other characters are
treated as separators.
"""

import json
import re
import warnings
from collections import Counter
from typing import Callable, Dict, Iterator, List, Optional, Sequence

import numpy as np

try:
    import tensorflow as tf
    import tensorflow_text as tf_text
except ImportError:  # TensorFlow Text is not installable on every platform
    tf = None
    tf_text = None

PAD_TOKEN, UNK_TOKEN = "[PAD]", "[UNK]"
PAD_ID, UNK_ID = 0, 1
TokenizeFn = Callable[[Sequence[str]], List[List[str]]]

_HTML_TAG = re.compile(r"<[^>]+>")
_NOT_WORD_CHAR = re.compile(r"[^a-z0-9' ]")


# --------------------------------------------------------------------------- #
# Tokenization backends: both produce identical tokens
# --------------------------------------------------------------------------- #
def tf_text_tokenize(texts: Sequence[str]) -> List[List[str]]:
    """Tokenize with TensorFlow Text (WhitespaceTokenizer after TF string normalisation)."""
    if tf_text is None:
        raise RuntimeError(
            "tensorflow-text is not installed. Install it with `pip install tensorflow-text` "
            "(its version must match your TensorFlow version) or use --tokenizer-backend python."
        )
    batch = tf.constant(list(texts), dtype=tf.string)
    batch = tf.strings.regex_replace(batch, r"<[^>]+>", " ")
    batch = tf.strings.lower(batch)
    batch = tf.strings.regex_replace(batch, r"[^a-z0-9' ]", " ")
    tokens = tf_text.WhitespaceTokenizer().tokenize(batch)          # RaggedTensor
    return [[word.decode("utf-8") for word in row] for row in tokens.to_list()]


def python_tokenize(texts: Sequence[str]) -> List[List[str]]:
    """Pure-Python equivalent of tf_text_tokenize (used when TensorFlow Text is unavailable)."""
    return [_NOT_WORD_CHAR.sub(" ", _HTML_TAG.sub(" ", str(t)).lower()).split() for t in texts]


def resolve_backend(backend: str = "auto") -> str:
    """Return "tf_text" or "python". "auto" prefers TensorFlow Text and falls back with a warning."""
    if backend not in ("auto", "tf_text", "python"):
        raise ValueError(f"Unknown tokenizer backend '{backend}'. Use auto, tf_text or python.")
    if backend == "auto":
        if tf_text is not None:
            return "tf_text"
        warnings.warn("tensorflow-text not found; using the equivalent pure-Python tokenizer.")
        return "python"
    return backend


def get_tokenize_fn(backend: str = "auto") -> TokenizeFn:
    return tf_text_tokenize if resolve_backend(backend) == "tf_text" else python_tokenize


# --------------------------------------------------------------------------- #
# Padding
# --------------------------------------------------------------------------- #
def pad_sequences(sequences: Sequence[Sequence[int]], max_len: int, padding: str = "post",
                  truncating: str = "post", value: int = PAD_ID) -> np.ndarray:
    """Pad / truncate every sequence to exactly `max_len` and return an int32 array.

    padding:    "post" adds `value` after the sequence, "pre" before it.
    truncating: "post" keeps the first max_len items, "pre" keeps the last max_len.
    Use post-padding with the LSTM: it enables the fast cuDNN kernel on GPU.
    """
    if max_len < 1:
        raise ValueError("max_len must be at least 1.")
    if padding not in ("pre", "post") or truncating not in ("pre", "post"):
        raise ValueError("padding and truncating must each be 'pre' or 'post'.")
    out = np.full((len(sequences), max_len), value, dtype=np.int32)
    for i, seq in enumerate(sequences):
        if len(seq) == 0:
            continue
        seq = seq[:max_len] if truncating == "post" else seq[-max_len:]
        if padding == "post":
            out[i, : len(seq)] = seq
        else:
            out[i, max_len - len(seq):] = seq
    return out


def _batches(items: Sequence[str], size: int) -> Iterator[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


# --------------------------------------------------------------------------- #
# Tokenizer
# --------------------------------------------------------------------------- #
class TextTokenizer:
    """Fit a vocabulary on training texts, then turn texts into padded id arrays."""

    def __init__(self, vocab_size: int = 20000, max_len: int = 256, padding: str = "post",
                 truncating: str = "post", backend: str = "auto",
                 tokenize_fn: Optional[TokenizeFn] = None, batch_size: int = 2048) -> None:
        if vocab_size < 3:
            raise ValueError("vocab_size must be at least 3 (padding, unknown, one word).")
        self.vocab_size_limit = vocab_size
        self.max_len = max_len
        self.padding = padding
        self.truncating = truncating
        self.batch_size = batch_size
        self.backend = "custom" if tokenize_fn else resolve_backend(backend)
        self._tokenize: TokenizeFn = tokenize_fn or get_tokenize_fn(self.backend)
        self.vocab: List[str] = []
        self.word_index: Dict[str, int] = {}

    @property
    def vocab_size(self) -> int:
        """Actual vocabulary size including [PAD] and [UNK] (use as the Embedding input_dim)."""
        return len(self.vocab)

    def fit(self, texts: Sequence[str]) -> "TextTokenizer":
        """Build the vocabulary from `texts` (the most frequent words, ties broken alphabetically)."""
        if len(texts) == 0:
            raise ValueError("Cannot fit a tokenizer on an empty list of texts.")
        counts: Counter = Counter()
        for batch in _batches(texts, self.batch_size):
            for tokens in self._tokenize(batch):
                counts.update(tokens)
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[: self.vocab_size_limit - 2]
        self._set_vocab([PAD_TOKEN, UNK_TOKEN] + [word for word, _ in ranked])
        return self

    def _set_vocab(self, vocab: List[str]) -> None:
        self.vocab = vocab
        self.word_index = {word: i for i, word in enumerate(vocab)}

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Texts -> int32 array of shape (len(texts), max_len). Unknown words become 1."""
        if not self.vocab:
            raise RuntimeError("Tokenizer is not fitted. Call fit() or load() first.")
        parts = []
        for batch in _batches(texts, self.batch_size):
            ids = [[self.word_index.get(w, UNK_ID) for w in tokens] for tokens in self._tokenize(batch)]
            parts.append(pad_sequences(ids, self.max_len, self.padding, self.truncating))
        return np.concatenate(parts) if parts else np.zeros((0, self.max_len), dtype=np.int32)

    def save(self, path: str) -> None:
        """Write vocabulary and settings to a JSON file."""
        if not self.vocab:
            raise RuntimeError("Tokenizer is not fitted; nothing to save.")
        payload = {
            "format_version": 1,
            "vocab": self.vocab,
            "vocab_size_limit": self.vocab_size_limit,
            "max_len": self.max_len,
            "padding": self.padding,
            "truncating": self.truncating,
            "backend": self.backend,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str, backend: str = "auto",
             tokenize_fn: Optional[TokenizeFn] = None) -> "TextTokenizer":
        """Load a tokenizer saved with save(). Both backends give identical tokens."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("format_version") != 1 or "vocab" not in data:
            raise ValueError(f"{path} is not a valid tokenizer file.")
        if data["vocab"][:2] != [PAD_TOKEN, UNK_TOKEN]:
            raise ValueError(f"{path}: vocabulary must start with {PAD_TOKEN}, {UNK_TOKEN}.")
        tok = cls(data["vocab_size_limit"], data["max_len"], data["padding"], data["truncating"],
                  backend=backend, tokenize_fn=tokenize_fn)
        tok._set_vocab(data["vocab"])
        return tok
