"""Train the LSTM sentiment model: preprocess, train with early stopping, evaluate, save.

Examples
--------
python train.py                                   # IMDB (downloaded automatically)
python train.py --max-samples 5000 --epochs 5     # quick experiment on a subset
python train.py --bidirectional --lstm-units 128
python train.py --csv reviews.csv --text-col review --label-col sentiment
"""

import argparse
import os
import time
from typing import Any, Dict

import numpy as np
from tensorflow import keras

from data import load_splits
from export import save_artifacts
from model import build_lstm_model, compile_model, count_params
from report import compute_metrics, write_report
from seeding import set_global_seed
from tokenizer import TextTokenizer


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train an LSTM sentiment classifier.")
    data = p.add_argument_group("data")
    data.add_argument("--csv", default=None, help="CSV with a text and a binary label column (default: IMDB)")
    data.add_argument("--text-col", default="text")
    data.add_argument("--label-col", default="label")
    data.add_argument("--max-samples", type=int, default=None, help="use at most N reviews per pool")
    data.add_argument("--val-split", type=float, default=0.2)
    data.add_argument("--test-split", type=float, default=0.15, help="CSV only; IMDB has an official test set")

    pre = p.add_argument_group("preprocessing")
    pre.add_argument("--vocab-size", type=int, default=20000, help="maximum vocabulary size")
    pre.add_argument("--max-len", type=int, default=256, help="sequences are padded/truncated to this length")
    pre.add_argument("--padding", choices=["post", "pre"], default="post")
    pre.add_argument("--truncating", choices=["post", "pre"], default="post")
    pre.add_argument("--tokenizer-backend", choices=["auto", "tf_text", "python"], default="auto")

    mdl = p.add_argument_group("model")
    mdl.add_argument("--embed-dim", type=int, default=128)
    mdl.add_argument("--lstm-units", type=int, default=64)
    mdl.add_argument("--dropout", type=float, default=0.3)
    mdl.add_argument("--bidirectional", action="store_true")

    trn = p.add_argument_group("training")
    trn.add_argument("--batch-size", type=int, default=64)
    trn.add_argument("--epochs", type=int, default=10, help="maximum epochs (early stopping may end sooner)")
    trn.add_argument("--patience", type=int, default=2, help="early-stopping patience (epochs)")
    trn.add_argument("--lr", type=float, default=1e-3)
    trn.add_argument("--seed", type=int, default=42)
    trn.add_argument("--deterministic", action="store_true", help="exactly repeatable run (slower on GPU)")
    trn.add_argument("--output-dir", default=os.path.join("outputs", "lstm_sentiment"))
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> Dict[str, Any]:
    """Full pipeline: load -> tokenize + pad -> LSTM -> train (early stopping) -> evaluate -> save."""
    set_global_seed(args.seed, args.deterministic)

    # Step 1: load the data (IMDB or CSV).
    splits = load_splits(args.csv, args.text_col, args.label_col, args.val_split, args.test_split,
                         args.max_samples, args.seed)
    sizes = {"train": len(splits.train[0]), "val": len(splits.val[0]), "test": len(splits.test[0])}
    print(f"Data: {splits.source}   {sizes}")

    # Steps 1-2: tokenize with TensorFlow Text and pad. The vocabulary is built from
    # the training reviews only, so nothing leaks from validation or test data.
    tokenizer = TextTokenizer(args.vocab_size, args.max_len, args.padding, args.truncating,
                              backend=args.tokenizer_backend).fit(splits.train[0])
    x_train, y_train = tokenizer.encode(splits.train[0]), splits.train[1]
    x_val, y_val = tokenizer.encode(splits.val[0]), splits.val[1]
    x_test, y_test = tokenizer.encode(splits.test[0]), splits.test[1]
    print(f"Tokenizer: {tokenizer.backend}, vocabulary {tokenizer.vocab_size:,}, "
          f"sequences {x_train.shape}")

    # Step 3: Embedding -> LSTM -> Dense.
    model = build_lstm_model(tokenizer.vocab_size, args.max_len, args.embed_dim, args.lstm_units,
                             args.dropout, args.bidirectional)
    compile_model(model, args.lr)
    model.summary()

    # Step 4: train with early stopping, then evaluate on the test set.
    callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                               restore_best_weights=True, verbose=1)]
    start = time.perf_counter()
    history = model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=args.epochs,
                        batch_size=args.batch_size, callbacks=callbacks, verbose=2)
    train_seconds = time.perf_counter() - start
    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}

    test_loss, test_acc = model.evaluate(x_test, y_test, batch_size=args.batch_size, verbose=0)
    probs = model.predict(x_test, batch_size=args.batch_size, verbose=0).ravel()
    metrics = compute_metrics(y_test, (probs >= 0.5).astype(int), splits.class_names)
    print(f"\nTest accuracy: {test_acc:.4f}   loss: {test_loss:.4f}")

    # Step 5: save the tokenizer and the model, plus the report.
    trainable, total = count_params(model)
    config = {**vars(args), "class_names": splits.class_names, "source": splits.source,
              "tokenizer_backend": tokenizer.backend, "vocab_size_actual": tokenizer.vocab_size}
    exported = save_artifacts(model, tokenizer, args.output_dir, config)
    report_path = write_report(args.output_dir, config, metrics, float(test_loss), sizes,
                               {"trainable": trainable, "total": total}, tokenizer.vocab_size,
                               hist, train_seconds)
    print(f"Saved model + tokenizer to {args.output_dir}/   Report: {report_path}")
    return {"metrics": metrics, "report": report_path, **exported}


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
