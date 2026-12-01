"""Evaluation and performance report (metrics, plots, Markdown). No TensorFlow needed."""

import os
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

History = Dict[str, List[float]]


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int],
                    class_names: Sequence[str]) -> Dict[str, Any]:
    """Accuracy, macro/weighted F1, per-class precision/recall/F1 and the confusion matrix."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(class_names)))
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    _, _, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class": [
            {"class": class_names[i], "precision": float(prec[i]), "recall": float(rec[i]),
             "f1": float(f1[i]), "support": int(support[i])}
            for i in labels
        ],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def plot_confusion_matrix(cm: Sequence[Sequence[int]], class_names: Sequence[str], path: str,
                          normalize: bool = True) -> None:
    """Save a labelled confusion-matrix heatmap. Rows = actual, columns = predicted."""
    cm = np.asarray(cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    shown = cm / np.where(row_sums == 0, 1, row_sums) if normalize else cm

    n = len(class_names)
    size = max(5.0, 0.7 * n + 3)
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(n), class_names, rotation=45, ha="right")
    ax.set_yticks(range(n), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix" + (" (row-normalised)" if normalize else ""))
    threshold = shown.max() / 2 if shown.size else 0
    for i in range(n):
        for j in range(n):
            text = f"{shown[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="white" if shown[i, j] > threshold else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training_curves(history: History, path: str, phase_boundary: Optional[int] = None) -> None:
    """Loss and accuracy per epoch. A dashed line marks where fine-tuning started."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (tk, vk, title) in zip(
        axes, [("loss", "val_loss", "Loss"), ("accuracy", "val_accuracy", "Accuracy")]
    ):
        ax.plot(history[tk], label="train")
        ax.plot(history[vk], label="validation")
        if phase_boundary:
            ax.axvline(phase_boundary - 0.5, color="gray", linestyle="--", label="fine-tuning starts")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_report_markdown(
    config: Dict[str, Any],
    metrics: Dict[str, Any],
    test_loss: float,
    sizes: Dict[str, int],
    params: Dict[str, int],
    train_seconds: float,
    epochs_run: Dict[str, int],
    model_size_mb: Optional[float] = None,
) -> str:
    """Assemble the Markdown performance report."""
    n_layers = config["trainable_layers"]
    layers_text = {0: "none (base frozen, feature extraction)", -1: "all"}.get(n_layers, f"last {n_layers}")
    lines = [
        "# Transfer Learning Performance Report",
        "",
        "## Configuration",
        "",
        "| Setting | Value |",
        "|---|---|",
        f"| Base model | {config['base_model']} ({config['weights']} weights) |",
        f"| Trainable base layers | {layers_text} |",
        f"| Image size | {config['img_size']}x{config['img_size']} |",
        f"| Data augmentation | {'on (flip, rotation, zoom, contrast)' if config['augment'] else 'off'} |",
        f"| Learning rate | {config['lr']} (head), {config['finetune_lr']} (fine-tuning) |",
        f"| Epochs run | head: {epochs_run['head']}, fine-tuning: {epochs_run['finetune']} |",
        f"| Seed / deterministic | {config['seed']} / {config['deterministic']} |",
        "",
        "## Dataset",
        "",
        f"- Classes ({len(config['class_names'])}): {', '.join(config['class_names'])}",
        f"- Images: {sizes['train']} train, {sizes['val']} validation, {sizes['test']} test",
        "",
        "## Model",
        "",
        f"- Parameters: {params['total']:,} total, {params['trainable']:,} trainable "
        f"({100 * params['trainable'] / max(params['total'], 1):.1f}%) in the final stage",
        f"- Training time: {train_seconds / 60:.1f} min",
    ]
    if model_size_mb is not None:
        lines.append(f"- Saved model size: {model_size_mb:.1f} MB")
    lines += [
        "",
        "## Test-set results",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Accuracy | {100 * metrics['accuracy']:.2f}% |",
        f"| Loss | {test_loss:.4f} |",
        f"| Macro F1 | {metrics['macro_f1']:.4f} |",
        f"| Weighted F1 | {metrics['weighted_f1']:.4f} |",
        "",
        "### Per-class results",
        "",
        "| Class | Precision | Recall | F1 | Images |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {c['class']} | {c['precision']:.3f} | {c['recall']:.3f} | {c['f1']:.3f} | {c['support']} |"
        for c in metrics["per_class"]
    ]
    lines += [
        "",
        "## Figures",
        "",
        "![Training curves](training_curves.png)",
        "",
        "![Confusion matrix](confusion_matrix.png)",
        "",
        "The test set was used only once, after training. Model selection used the validation set.",
    ]
    return "\n".join(lines) + "\n"


def write_report(output_dir: str, config: Dict[str, Any], metrics: Dict[str, Any],
                 test_loss: float, sizes: Dict[str, int], params: Dict[str, int],
                 train_seconds: float, history: History, epochs_run: Dict[str, int],
                 phase_boundary: Optional[int], model_size_mb: Optional[float] = None) -> str:
    """Write report.md, training_curves.png and confusion_matrix.png; return the report path."""
    os.makedirs(output_dir, exist_ok=True)
    plot_training_curves(history, os.path.join(output_dir, "training_curves.png"), phase_boundary)
    plot_confusion_matrix(metrics["confusion_matrix"], config["class_names"],
                          os.path.join(output_dir, "confusion_matrix.png"))
    path = os.path.join(output_dir, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(build_report_markdown(config, metrics, test_loss, sizes, params,
                                      train_seconds, epochs_run, model_size_mb))
    return path
