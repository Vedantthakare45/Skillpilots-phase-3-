"""Train a transfer-learning image classifier with a configurable base model.

Examples
--------
# feature extraction only (base frozen)
python train.py --data-dir my_dataset

# fine-tune the last 30 layers of MobileNetV2
python train.py --data-dir my_dataset --trainable-layers 30

# different base model, unfreeze everything, 160x160 images
python train.py --data-dir my_dataset --base-model resnet50 --trainable-layers -1 --img-size 160

Training runs in up to two phases:
  1. head phase:      base frozen, only the new classification head is trained
  2. fine-tune phase: only if --trainable-layers != 0; the chosen number of base
                      layers is unfrozen and trained with a much lower learning rate
"""

import argparse
import os
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
from tensorflow import keras

from data import make_datasets
from export import export_model
from model import BASE_MODELS, build_transfer_model, count_params, get_preprocess_fn, set_trainable_layers
from report import compute_metrics, write_report
from seeding import set_global_seed


def trainable_layers_arg(value: str) -> int:
    """argparse type: an integer >= -1."""
    n = int(value)
    if n < -1:
        raise argparse.ArgumentTypeError("must be -1 (all layers), 0 (none) or a positive integer")
    return n


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Transfer-learning image classifier.")
    p.add_argument("--data-dir", required=True, help="folder with one sub-folder of images per class")
    p.add_argument("--base-model", choices=sorted(BASE_MODELS), default="mobilenet_v2")
    p.add_argument("--trainable-layers", type=trainable_layers_arg, default=0,
                   help="base layers to train, counted from the end: 0 = freeze all (default), "
                        "N = last N layers, -1 = all layers")
    p.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    p.add_argument("--img-size", type=int, default=224, help="images are resized to SIZE x SIZE")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--head-epochs", type=int, default=10, help="max epochs for the head phase")
    p.add_argument("--finetune-epochs", type=int, default=10, help="max epochs for the fine-tune phase")
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate, head phase")
    p.add_argument("--finetune-lr", type=float, default=1e-5, help="learning rate, fine-tune phase")
    p.add_argument("--patience", type=int, default=4, help="early-stopping patience (epochs)")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--head-units", type=int, default=128, help="hidden units in the new head (0 = none)")
    p.add_argument("--val-split", type=float, default=0.15)
    p.add_argument("--test-split", type=float, default=0.15)
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True,
                   help="data augmentation on the training set (default on)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--deterministic", action="store_true", help="exactly repeatable run (slower on GPU)")
    p.add_argument("--saved-model", action="store_true", help="also export a TensorFlow SavedModel")
    p.add_argument("--output-dir", default=None, help="default: outputs/<base-model>_tl<N>")
    args = p.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = os.path.join("outputs", f"{args.base_model}_tl{args.trainable_layers}")
    return args


def compile_model(model: keras.Model, lr: float) -> None:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",   # integer class labels
        metrics=["accuracy"],
    )


def fit_phase(model: keras.Model, train_ds, val_ds, epochs: int, patience: int) -> Dict[str, list]:
    """Train for up to `epochs` with early stopping (restores the best weights)."""
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=max(1, patience // 2), min_lr=1e-7, verbose=1),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                        callbacks=callbacks, verbose=2)
    return {k: [float(v) for v in vals] for k, vals in history.history.items()}


def predict_dataset(model: keras.Model, ds) -> Tuple[np.ndarray, np.ndarray]:
    """Return (true labels, predicted labels) for every batch in `ds`."""
    y_true, y_pred = [], []
    for images, labels in ds:
        y_pred.append(np.argmax(model.predict_on_batch(images), axis=1))
        y_true.append(labels.numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


def run(args: argparse.Namespace) -> Dict[str, Any]:
    """Full pipeline: data -> model -> train -> evaluate -> export -> report."""
    set_global_seed(args.seed, args.deterministic)
    img_size = (args.img_size, args.img_size)

    data = make_datasets(
        args.data_dir, img_size, args.batch_size, get_preprocess_fn(args.base_model),
        val_split=args.val_split, test_split=args.test_split, augment=args.augment, seed=args.seed,
    )
    print(f"Classes: {data.class_names}   Split sizes: {data.sizes}")

    # Step 1-2: pre-trained base without top layers + new head. Start with the base frozen.
    model, base = build_transfer_model(
        args.base_model, len(data.class_names), img_size, trainable_layers=0,
        weights=args.weights, dropout=args.dropout, head_units=args.head_units,
    )

    start = time.perf_counter()

    # Phase 1: train the new head only.
    compile_model(model, args.lr)
    print(f"\n=== Phase 1: training the new head (base frozen) ===")
    history = fit_phase(model, data.train_ds, data.val_ds, args.head_epochs, args.patience)
    epochs_run = {"head": len(history["loss"]), "finetune": 0}
    phase_boundary: Optional[int] = None

    # Step 3: user-chosen number of trainable base layers (CLI flag).
    if args.trainable_layers != 0:
        unfrozen = set_trainable_layers(base, args.trainable_layers)
        print(f"\n=== Phase 2: fine-tuning {unfrozen} base layers (lr={args.finetune_lr}) ===")
        compile_model(model, args.finetune_lr)       # must recompile after changing trainable
        tuned = fit_phase(model, data.train_ds, data.val_ds, args.finetune_epochs, args.patience)
        phase_boundary = epochs_run["head"]
        epochs_run["finetune"] = len(tuned["loss"])
        history = {k: history[k] + tuned.get(k, []) for k in history}

    train_seconds = time.perf_counter() - start
    trainable, total = count_params(model)

    # Step 5: evaluate on the held-out test set, export, report.
    test_loss, _ = model.evaluate(data.test_ds, verbose=0)
    y_true, y_pred = predict_dataset(model, data.test_ds)
    metrics = compute_metrics(y_true, y_pred, data.class_names)

    config = {**{k: v for k, v in vars(args).items()}, "class_names": data.class_names,
              "preprocessing": f"keras.applications.{BASE_MODELS[args.base_model][1]}.preprocess_input"}
    exported = export_model(model, args.output_dir, data.class_names, config, args.saved_model)
    report_path = write_report(
        args.output_dir, config, metrics, float(test_loss), data.sizes,
        {"trainable": trainable, "total": total}, train_seconds, history, epochs_run,
        phase_boundary, exported["size_mb"],
    )

    print(f"\nTest accuracy: {metrics['accuracy']:.4f}")
    print(f"Model saved to {exported['model_path']}")
    print(f"Report written to {report_path}")
    return {"metrics": metrics, "report": report_path, **exported}


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
