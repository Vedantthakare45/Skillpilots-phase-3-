"""Tests for tokenization, vocabulary, padding and saving the tokenizer (no TensorFlow needed)."""

import json

import numpy as np
import pytest

import tokenizer as tk
from tokenizer import (PAD_TOKEN, UNK_TOKEN, TextTokenizer, pad_sequences, python_tokenize,
                       resolve_backend)

TEXTS = ["good good good movie", "bad movie", "good bad ugly"]


def fitted(**kwargs) -> TextTokenizer:
    return TextTokenizer(vocab_size=10, max_len=5, backend="python", **kwargs).fit(TEXTS)


# ---------- python_tokenize ----------
def test_tokenize_strips_html_lowercases_and_removes_punctuation():
    out = python_tokenize(["Great <br /><br />movie!!! It's 10/10."])
    assert out == [["great", "movie", "it's", "10", "10"]]


def test_tokenize_empty_and_whitespace_only():
    assert python_tokenize(["", "   \n\t "]) == [[], []]


def test_tokenize_treats_non_ascii_as_separator():
    assert python_tokenize(["naïve"]) == [["na", "ve"]]    # documented: English-oriented normalisation


# ---------- pad_sequences ----------
def test_pad_post_and_truncate_post():
    out = pad_sequences([[1, 2], [3, 4, 5, 6]], 3)
    assert out.tolist() == [[1, 2, 0], [3, 4, 5]] and out.dtype == np.int32


def test_pad_pre():
    assert pad_sequences([[1, 2]], 4, padding="pre").tolist() == [[0, 0, 1, 2]]


def test_truncate_pre_keeps_the_end():
    assert pad_sequences([[3, 4, 5, 6]], 3, truncating="pre").tolist() == [[4, 5, 6]]


def test_pad_empty_sequence_and_exact_length():
    assert pad_sequences([[], [1, 2, 3]], 3).tolist() == [[0, 0, 0], [1, 2, 3]]


def test_pad_invalid_arguments():
    with pytest.raises(ValueError):
        pad_sequences([[1]], 0)
    with pytest.raises(ValueError):
        pad_sequences([[1]], 3, padding="middle")
    with pytest.raises(ValueError):
        pad_sequences([[1]], 3, truncating="x")


# ---------- vocabulary ----------
def test_vocab_is_ordered_by_frequency_then_alphabetically():
    tok = fitted()
    # counts: good 4, bad 2, movie 2, ugly 1
    assert tok.vocab == [PAD_TOKEN, UNK_TOKEN, "good", "bad", "movie", "ugly"]
    assert tok.vocab_size == 6
    assert tok.word_index["good"] == 2


def test_vocab_size_limit_keeps_most_frequent_words():
    tok = TextTokenizer(vocab_size=4, max_len=5, backend="python").fit(TEXTS)
    assert tok.vocab == [PAD_TOKEN, UNK_TOKEN, "good", "bad"]


def test_vocab_size_too_small_rejected():
    with pytest.raises(ValueError):
        TextTokenizer(vocab_size=2)


def test_fit_on_empty_list_rejected():
    with pytest.raises(ValueError):
        TextTokenizer(backend="python").fit([])


# ---------- encode ----------
def test_encode_maps_words_pads_and_marks_unknown():
    tok = fitted()
    out = tok.encode(["good movie", "excellent good", ""])
    assert out.shape == (3, 5) and out.dtype == np.int32
    assert out.tolist() == [[2, 4, 0, 0, 0], [1, 2, 0, 0, 0], [0, 0, 0, 0, 0]]


def test_encode_truncates_long_texts():
    tok = TextTokenizer(vocab_size=10, max_len=2, backend="python").fit(TEXTS)
    assert tok.encode(["good bad ugly movie"]).tolist() == [[2, 3]]


def test_encode_before_fit_raises():
    with pytest.raises(RuntimeError):
        TextTokenizer(backend="python").encode(["x"])


def test_encode_empty_list():
    assert fitted().encode([]).shape == (0, 5)


def test_batching_does_not_change_results():
    texts = TEXTS * 3
    small = TextTokenizer(vocab_size=10, max_len=5, backend="python", batch_size=2).fit(texts)
    big = TextTokenizer(vocab_size=10, max_len=5, backend="python", batch_size=1000).fit(texts)
    assert small.vocab == big.vocab
    np.testing.assert_array_equal(small.encode(texts), big.encode(texts))


def test_vocabulary_comes_only_from_the_fitted_texts():
    assert fitted().encode(["fantastic"]).tolist() == [[1, 0, 0, 0, 0]]     # unseen word -> [UNK]


def test_custom_tokenize_fn_is_used():
    tok = TextTokenizer(vocab_size=10, max_len=3, tokenize_fn=lambda ts: [t.split("-") for t in ts])
    tok.fit(["a-b-a"])
    assert tok.backend == "custom" and tok.encode(["b-a"]).tolist() == [[3, 2, 0]]


# ---------- save / load ----------
def test_save_and_load_roundtrip(tmp_path):
    tok = fitted(padding="pre")
    path = str(tmp_path / "tokenizer.json")
    tok.save(path)
    loaded = TextTokenizer.load(path, backend="python")
    assert loaded.vocab == tok.vocab and loaded.max_len == 5 and loaded.padding == "pre"
    probe = ["good movie", "totally unknown words here", "bad"]
    np.testing.assert_array_equal(loaded.encode(probe), tok.encode(probe))


def test_saved_file_is_plain_json(tmp_path):
    path = tmp_path / "t.json"
    fitted().save(str(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["vocab"][:2] == [PAD_TOKEN, UNK_TOKEN] and data["max_len"] == 5


def test_save_unfitted_raises(tmp_path):
    with pytest.raises(RuntimeError):
        TextTokenizer(backend="python").save(str(tmp_path / "t.json"))


@pytest.mark.parametrize("content", ['{"nope": 1}', '{"format_version": 1, "vocab": ["a", "b"]}'])
def test_load_rejects_invalid_files(tmp_path, content):
    path = tmp_path / "bad.json"
    path.write_text(content)
    with pytest.raises(ValueError):
        TextTokenizer.load(str(path), backend="python")


# ---------- backends ----------
def test_resolve_backend():
    assert resolve_backend("python") == "python"
    with pytest.raises(ValueError):
        resolve_backend("bogus")


@pytest.mark.skipif(tk.tf_text is not None, reason="tensorflow-text is installed")
def test_tf_text_backend_without_package_gives_helpful_error():
    with pytest.raises(RuntimeError, match="tensorflow-text"):
        tk.tf_text_tokenize(["x"])


@pytest.mark.skipif(tk.tf_text is None, reason="needs tensorflow-text")
def test_real_tf_text_matches_python_tokenizer():
    samples = ["Great <br /><br />movie!!! It's 10/10.", "", "  Two   spaces\tand\nnewlines ",
               "ALL CAPS & symbols #1 @home", "<p>html</p> only <b>bold</b>", "naïve café"]
    assert tk.tf_text_tokenize(samples) == python_tokenize(samples)


@pytest.mark.skipif(tk.tf_text is None, reason="needs tensorflow-text")
def test_real_auto_backend_prefers_tf_text():
    assert resolve_backend("auto") == "tf_text"
