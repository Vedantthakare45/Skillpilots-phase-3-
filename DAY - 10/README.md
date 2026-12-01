# LSTM Sentiment Analysis Pipeline

A reusable pipeline that tokenizes text with **TensorFlow Text**, pads it, trains an **Embedding -> LSTM -> Dense** sentiment classifier with **early stopping**, and saves the **tokenizer and model** together for later inference. It trains on the IMDB movie reviews by default, or on any CSV of your own.

Put all files in **one folder** (they import each other).

## Files

| File | Purpose |
|------|---------|
| `tokenizer.py` | `TextTokenizer`: TF Text tokenization, vocabulary, padding, save/load as JSON |
| `data.py` | Loads IMDB (via TensorFlow Datasets) or a CSV; stratified train/validation/test splits |
| `model.py` | Embedding -> LSTM -> Dense model |
| `train.py` | Command-line entry point: load, tokenize, train, evaluate, save, report |
| `export.py` | Saves `model.keras`, `tokenizer.json`, `config.json` |
| `predict.py` | `SentimentPredictor` class and command-line inference |
| `report.py` | Test metrics, plots and `report.md` |
| `seeding.py` | Seeds Python, NumPy and TensorFlow |
| `test_*.py` | pytest suite |

## Setup

Use Python 3.9 to 3.12.

```bash
pip install -r requirements.txt
pytest -q          # optional
```

`tensorflow-text` must match your TensorFlow version (`pip` normally resolves this). It is not available on every platform; if it is missing, the pipeline automatically falls back to an equivalent pure-Python tokenizer that produces the **same tokens** and prints a warning. Force a choice with `--tokenizer-backend tf_text` or `python`.

## Quick start

```bash
# Quick experiment: 5,000 reviews per pool, 5 epochs
python train.py --max-samples 5000 --epochs 5

# Full IMDB run (25,000 train / 25,000 test reviews, downloaded automatically, about 80 MB)
python train.py

# Your own CSV with a text column and a two-value label column
python train.py --csv reviews.csv --text-col review --label-col sentiment

# Use the trained model
python predict.py "A wonderful, moving film." "Dull and far too long."
python predict.py --file new_reviews.txt        # one review per line
```

## The five steps

1. **Load and tokenize with TensorFlow Text.** Each review is cleaned with TensorFlow string ops (HTML tags removed, lowercased, only letters, digits and apostrophes kept) and split with `tf_text.WhitespaceTokenizer`. A vocabulary of the most frequent words is built from the **training reviews only**; id 0 is padding and id 1 is unknown words.
2. **Pad to a uniform length.** Every review is padded or truncated to `--max-len` (default 256) tokens. Post-padding is the default because it lets the LSTM use the fast cuDNN GPU kernel.
3. **Model.** `Embedding(mask_zero=True)` -> `LSTM` -> `Dropout` -> `Dense(1, sigmoid)`. The mask makes the LSTM ignore padding. Add `--bidirectional` for a bidirectional LSTM.
4. **Train with early stopping.** Adam with binary cross-entropy; `EarlyStopping` watches validation loss (`--patience`, default 2) and restores the best weights. Accuracy is then measured once on the test set.
5. **Save for inference.** `model.keras` + `tokenizer.json` + `config.json` in `outputs/lstm_sentiment/`. The model only understands ids from its own tokenizer, so they are always saved and loaded together.

## Outputs

Written to `--output-dir` (default `outputs/lstm_sentiment/`):

| File | Content |
|---|---|
| `model.keras` | trained model |
| `tokenizer.json` | vocabulary and preprocessing settings |
| `config.json` | all settings used and the class names |
| `report.md` | performance report: accuracy, loss, F1, per-class table, training summary, configuration |
| `training_curves.png` | loss and accuracy per epoch, with the early-stopping epoch marked |
| `confusion_matrix.png` | test-set confusion matrix |

## Using the model in your own code

```python
from predict import SentimentPredictor

predictor = SentimentPredictor.load("outputs/lstm_sentiment")
predictor.predict(["I loved every minute.", "Boring, predictable and slow."])
# [{'text': ..., 'label': 'positive', 'confidence': 0.93, 'positive_probability': 0.93}, ...]

predictor.predict_proba(["some review"])      # numpy array of positive probabilities
```

The tokenizer is reusable on its own:

```python
from tokenizer import TextTokenizer

tok = TextTokenizer(vocab_size=20000, max_len=256).fit(train_texts)
ids = tok.encode(["a great movie"])           # int32 array of shape (1, 256)
tok.save("tokenizer.json")
tok = TextTokenizer.load("tokenizer.json")
```

## CSV format

```
text,label
"I loved this film, truly.",1
"Hated every minute.",0
```

The label column must contain exactly two distinct values: `0`/`1`, or two words such as `negative`/`positive`. With words, they are sorted alphabetically and the **second one is the "positive" class** (probability output). Rows with an empty text or label are skipped, and quoted multi-line reviews are supported. The CSV is split 65% train, 20% validation, 15% test (`--val-split`, `--test-split`).

## All options

| Flag | Default | Meaning |
|---|---|---|
| `--csv`, `--text-col`, `--label-col` | IMDB, `text`, `label` | data source |
| `--max-samples` | all | at most N reviews per pool |
| `--val-split`, `--test-split` | 0.2, 0.15 | split fractions (test split is CSV only; IMDB has an official test set) |
| `--vocab-size` | 20000 | maximum vocabulary size |
| `--max-len` | 256 | sequence length |
| `--padding`, `--truncating` | post, post | `post` or `pre` |
| `--tokenizer-backend` | auto | `auto`, `tf_text`, `python` |
| `--embed-dim`, `--lstm-units`, `--dropout` | 128, 64, 0.3 | model size |
| `--bidirectional` | off | bidirectional LSTM |
| `--batch-size`, `--epochs`, `--patience`, `--lr` | 64, 10, 2, 1e-3 | training |
| `--seed`, `--deterministic` | 42, off | reproducibility (`--deterministic` is slower on GPU) |
| `--output-dir` | outputs/lstm_sentiment | |

## Design notes

- **No leakage:** the vocabulary is fitted on training reviews only; validation and test words not in it become the unknown token. The IMDB test set is used once, at the end.
- **Same tokens on both backends:** TF Text and the pure-Python fallback implement identical normalisation, and a test checks they agree when `tensorflow-text` is installed.
- **English-oriented:** characters other than a-z, 0-9 and apostrophes act as separators (for example `naïve` becomes `na ve`). For other languages, change the normalisation in `tokenizer.py`.
- **Memory:** the tokenized IMDB data is a few tens of MB of int32 ids and is kept in memory; the raw text is tokenized in batches of 2,048.
- **Reproducibility:** `seeding.py` seeds everything at the start of a run.

## Tests

```bash
pytest -q
```

Covers HTML/case/punctuation handling, padding and truncation, vocabulary ordering and size limits, encoding, unknown words, batching, saving and loading, CSV parsing and label handling, stratified splitting, the CLI, metrics, the report, saving artifacts and the predictor. Tests named `test_real_*` build a real Keras model (including a check that padding is masked); the TF Text parity test runs when `tensorflow-text` is installed.
