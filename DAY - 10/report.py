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
    """Accuracy, macro F1, per-class precision/recall/F1 and the confusion matrix."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(class_names)))
    prec, rec, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(np.mean(f1)),
        "per_class": [
            {"class": class_names[i], "precision": float(prec[i]), "recall": float(rec[i]),
             "f1": float(f1[i]), "support": int(support[i])}
            for i in labels
        ],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def plot_confusion_matrix(cm: Sequence[Sequence[int]], class_names: Sequence[str], path: str) -> None:
    """Save a confusion-matrix heatmap with counts. Rows = actual, columns = predicted."""
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    n = len(class_names)
    ax.set_xticks(range(n), class_names)
    ax.set_yticks(range(n), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (test set)")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training_curves(history: History, path: str, best_epoch: Optional[int] = None) -> None:
    """Loss and accuracy per epoch; a dashed line marks the epoch early stopping restored."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (tk, vk, title) in zip(
        axes, [("loss", "val_loss", "Loss"), ("accuracy", "val_accuracy", "Accuracy")]
    ):
        ax.plot(history[tk], label="train")
        ax.plot(history[vk], label="validation")
        if best_epoch:
            ax.axvline(best_epoch - 1, color="gray", linestyle="--", label="best epoch")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_report_markdown(config: Dict[str, Any], metrics: Dict[str, Any], test_loss: float,
                          sizes: Dict[str, int], params: Dict[str, int], vocab_size: int,
                          epochs_run: int, best_epoch: int, train_seconds: float,
                          history: History) -> str:
    """Assemble the Markdown performance report."""
    lines = [
        "# LSTM Sentiment Analysis: Performance Report",
        "",
        "## Test-set results",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Accuracy | {100 * metrics['accuracy']:.2f}% |",
        f"| Loss | {test_loss:.4f} |",
        f"| Macro F1 | {metrics['macro_f1']:.4f} |",
        "",
        "| Class | Precision | Recall | F1 | Reviews |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {c['class']} | {c['precision']:.3f} | {c['recall']:.3f} | {c['f1']:.3f} | {c['support']} |"
        for c in metrics["per_class"]
    ]
    lines += [
        "",
        "## Training",
        "",
        f"- Early stopping: ran {epochs_run} epochs, best epoch {best_epoch} "
        f"(patience {config['patience']}); weights from the best epoch are used",
        f"- Best validation accuracy: {100 * history['val_accuracy'][best_epoch - 1]:.2f}%, "
        f"validation loss {history['val_loss'][best_epoch - 1]:.4f}",
        f"- Training time: {train_seconds / 60:.1f} min",
        "",
        "## Configuration",
        "",
        "| Setting | Value |",
        "|---|---|",
        f"| Data source | {config['source']} |",
        f"| Reviews | {sizes['train']} train, {sizes['val']} validation, {sizes['test']} test |",
        f"| Tokenizer | {config['tokenizer_backend']}, vocabulary {vocab_size:,} words, "
        f"sequences padded to {config['max_len']} ({config['padding']}-padding) |",
        f"| Model | Embedding({config['embed_dim']}) -> "
        f"{'Bidirectional ' if config['bidirectional'] else ''}LSTM({config['lstm_units']}) "
        f"-> Dropout({config['dropout']}) -> Dense(1, sigmoid) |",
        f"| Parameters | {params['total']:,} |",
        f"| Optimizer | Adam, learning rate {config['lr']}, batch size {config['batch_size']} |",
        f"| Seed / deterministic | {config['seed']} / {config['deterministic']} |",
        "",
        "## Figures",
        "",
        "![Training curves](training_curves.png)",
        "",
        "![Confusion matrix](confusion_matrix.png)",
        "",
        "The test set was used only once, after training. Early stopping and model selection used the validation set.",
    ]
    return "\n".join(lines) + "\n"


def write_report(output_dir: str, config: Dict[str, Any], metrics: Dict[str, Any], test_loss: float,
                 sizes: Dict[str, int], params: Dict[str, int], vocab_size: int,
                 history: History, train_seconds: float) -> str:
    """Write report.md, training_curves.png and confusion_matrix.png; return the report path."""
    os.makedirs(output_dir, exist_ok=True)
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    plot_training_curves(history, os.path.join(output_dir, "training_curves.png"), best_epoch)
    plot_confusion_matrix(metrics["confusion_matrix"], config["class_names"],
                          os.path.join(output_dir, "confusion_matrix.png"))
    path = os.path.join(output_dir, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(build_report_markdown(config, metrics, test_loss, sizes, params, vocab_size,
                                      len(history["val_loss"]), best_epoch, train_seconds, history))
    return path
