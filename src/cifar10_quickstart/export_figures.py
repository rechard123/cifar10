from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def read_metrics(path: Path) -> list[dict[str, float]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = []
        for row in csv.DictReader(f):
            rows.append({key: float(value) for key, value in row.items()})
        return rows


def read_confusion_matrix(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        classes = header[1:]
        values = []
        for row in reader:
            values.append([int(value) for value in row[1:]])
    return classes, np.asarray(values, dtype=np.int64)


def save_learning_curves(metrics: list[dict[str, float]], output_path: Path, title: str) -> None:
    epochs = [int(row["epoch"]) for row in metrics]
    train_loss = [row["train_loss"] for row in metrics]
    val_loss = [row["val_loss"] for row in metrics]
    train_acc = [row["train_accuracy"] for row in metrics]
    val_acc = [row["val_accuracy"] for row in metrics]
    lr = [row["lr"] for row in metrics]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle(title, fontsize=16, fontweight="bold")

    axes[0].plot(epochs, train_loss, label="train", linewidth=2)
    axes[0].plot(epochs, val_loss, label="val", linewidth=2)
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross entropy")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, label="train", linewidth=2)
    axes[1].plot(epochs, val_acc, label="val", linewidth=2)
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    axes[2].plot(epochs, lr, color="#7a5195", linewidth=2)
    axes[2].set_title("Learning Rate")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("LR")
    axes[2].grid(alpha=0.25)
    axes[2].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(classes: list[str], matrix: np.ndarray, output_path: Path, title: str) -> None:
    row_sums = matrix.sum(axis=1, keepdims=True).clip(min=1)
    normalized = matrix / row_sums

    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(normalized, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Recall by class")
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Target")
    ax.set_xticks(np.arange(len(classes)), labels=classes, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(classes)), labels=classes)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            count = matrix[i, j]
            value = normalized[i, j]
            color = "white" if value > 0.55 else "black"
            ax.text(j, i, f"{count}", ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_result_summary(results: dict[str, object], output_path: Path, title: str) -> None:
    lines = [
        ("Model", str(results["model"])),
        ("Best epoch", str(results["best_epoch"])),
        ("Best val accuracy", f"{float(results['best_val_accuracy']):.4f}"),
        ("Test accuracy", f"{float(results['test_accuracy']):.4f}"),
        ("Test loss", f"{float(results['test_loss']):.4f}"),
        ("TensorBoard", "enabled" if results.get("tensorboard_enabled") else "disabled"),
    ]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axis("off")
    ax.set_title(title, fontsize=18, fontweight="bold", pad=18)

    y = 0.78
    for label, value in lines:
        ax.text(0.12, y, label, fontsize=13, fontweight="bold", transform=ax.transAxes)
        ax.text(0.56, y, value, fontsize=13, transform=ax.transAxes)
        y -= 0.11

    ax.text(
        0.12,
        0.05,
        "Files: config.json, metrics.csv, results.json, confusion_matrix.csv, checkpoints/best.pt",
        fontsize=9,
        color="#555555",
        transform=ax.transAxes,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def export_run(run_dir: Path) -> list[Path]:
    metrics_path = run_dir / "metrics.csv"
    results_path = run_dir / "results.json"
    confusion_path = run_dir / "confusion_matrix.csv"
    missing = [path for path in (metrics_path, results_path, confusion_path) if not path.exists()]
    if missing:
        missing_text = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing required run files: {missing_text}")

    with results_path.open("r", encoding="utf-8") as f:
        results = json.load(f)

    model_name = str(results["model"])
    figure_dir = run_dir / "figures"
    metrics = read_metrics(metrics_path)
    classes, matrix = read_confusion_matrix(confusion_path)

    outputs = [
        figure_dir / "learning_curves.png",
        figure_dir / "confusion_matrix.png",
        figure_dir / "result_summary.png",
    ]
    save_learning_curves(metrics, outputs[0], f"{model_name} learning curves")
    save_confusion_matrix(classes, matrix, outputs[1], f"{model_name} confusion matrix")
    save_result_summary(results, outputs[2], f"{model_name} result summary")
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export static figures for a finished run.")
    parser.add_argument("run_dirs", nargs="+", help="Run directories containing metrics/results files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for run_dir_text in args.run_dirs:
        run_dir = Path(run_dir_text)
        outputs = export_run(run_dir)
        print(f"exported {run_dir}")
        for output in outputs:
            print(f"  {output}")


if __name__ == "__main__":
    main()

