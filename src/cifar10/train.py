from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import DataLoader

from .data import build_dataloaders
from .metrics import accuracy_from_confusion, confusion_matrix
from .models import build_model


@dataclass
class EpochResult:
    loss: float
    accuracy: float
    confusion: torch.Tensor


class NullWriter:
    def add_scalar(self, *args, **kwargs) -> None:
        pass

    def add_text(self, *args, **kwargs) -> None:
        pass

    def add_figure(self, *args, **kwargs) -> None:
        pass

    def close(self) -> None:
        pass


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    num_classes: int,
) -> EpochResult:
    model.train()
    total_loss = 0.0
    total_seen = 0
    matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = inputs.size(0)
        total_loss += loss.item() * batch_size
        total_seen += batch_size
        preds = logits.argmax(dim=1).detach().cpu()
        matrix += confusion_matrix(preds, targets.detach().cpu(), num_classes)

    return EpochResult(
        loss=total_loss / total_seen,
        accuracy=accuracy_from_confusion(matrix),
        confusion=matrix,
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> EpochResult:
    model.eval()
    total_loss = 0.0
    total_seen = 0
    matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(inputs)
        loss = criterion(logits, targets)

        batch_size = inputs.size(0)
        total_loss += loss.item() * batch_size
        total_seen += batch_size
        preds = logits.argmax(dim=1).cpu()
        matrix += confusion_matrix(preds, targets.cpu(), num_classes)

    return EpochResult(
        loss=total_loss / total_seen,
        accuracy=accuracy_from_confusion(matrix),
        confusion=matrix,
    )


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler,
    epoch: int,
    best_val_accuracy: float,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_val_accuracy": best_val_accuracy,
            "args": vars(args),
        },
        path,
    )


def save_config(path: Path, args: argparse.Namespace, device: torch.device) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["device"] = str(device)
    config["torch_version"] = torch.__version__
    config["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        config["cuda_device_name"] = torch.cuda.get_device_name(0)
    with path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def append_metrics_csv(path: Path, row: dict[str, float | int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def save_results(path: Path, results: dict[str, float | str | int | bool]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def prepare_run_outputs(output_dir: Path) -> None:
    for name in ("metrics.csv", "results.json", "confusion_matrix.csv"):
        path = output_dir / name
        if path.exists():
            path.unlink()


def write_confusion_csv(path: Path, matrix: torch.Tensor, classes: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["target\\pred", *classes])
        for class_name, row in zip(classes, matrix.tolist()):
            writer.writerow([class_name, *row])


def log_confusion_text(
    writer,
    tag: str,
    matrix: torch.Tensor,
    classes: tuple[str, ...],
    step: int,
) -> None:
    rows = ["| target \\ pred | " + " | ".join(classes) + " |"]
    rows.append("|" + "|".join(["---"] * (len(classes) + 1)) + "|")
    for class_name, row in zip(classes, matrix.tolist()):
        rows.append("| " + class_name + " | " + " | ".join(str(v) for v in row) + " |")
    writer.add_text(tag, "\n".join(rows), step)


def log_confusion_figure(
    writer,
    tag: str,
    matrix: torch.Tensor,
    classes: tuple[str, ...],
    step: int,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 8))
    image = ax.imshow(matrix.numpy(), interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="Target",
        xlabel="Predicted",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = matrix.max().item() / 2 if matrix.numel() else 0
    for i in range(matrix.size(0)):
        for j in range(matrix.size(1)):
            value = int(matrix[i, j].item())
            color = "white" if value > threshold else "black"
            ax.text(j, i, value, ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()
    writer.add_figure(tag, fig, step)
    plt.close(fig)


def build_writer(log_dir: Path):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ModuleNotFoundError:
        print("tensorboard is not installed; training will run without TensorBoard logs.")
        return NullWriter(), False
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        return SummaryWriter(log_dir=str(log_dir)), True
    except OSError as exc:
        print(f"tensorboard log directory is not writable: {exc}")
        print("training will run without TensorBoard logs.")
        return NullWriter(), False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CIFAR-10 classifier with PyTorch.")
    parser.add_argument("--model", default="simple-cnn", choices=["simple-cnn", "resnet18"])
    parser.add_argument("--run-name", default=None, help="Output subdirectory name. Defaults to --model.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="runs/cifar10")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--val-size", type=int, default=5_000)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr-patience", type=int, default=3)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--scheduler", default="plateau", choices=["plateau", "cosine"])
    parser.add_argument("--eta-min", type=float, default=1e-6)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--auto-augment", action="store_true")
    parser.add_argument("--random-erasing", type=float, default=0.0)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    run_name = args.run_name or args.model
    output_dir = Path(args.output_dir) / run_name
    checkpoint_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    prepare_run_outputs(output_dir)
    tensorboard_dir = output_dir / "tensorboard"
    writer, tensorboard_enabled = build_writer(tensorboard_dir)
    save_config(output_dir / "config.json", args, device)

    loaders = build_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_size=args.val_size,
        num_workers=args.num_workers,
        seed=args.seed,
        auto_augment=args.auto_augment,
        random_erasing=args.random_erasing,
    )
    model = build_model(args.model, num_classes=len(loaders.classes)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.scheduler == "plateau":
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=args.lr_factor,
            patience=args.lr_patience,
        )
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.eta_min)

    best_val_accuracy = -float("inf")
    stale_epochs = 0
    best_checkpoint = checkpoint_dir / "best.pt"
    latest_checkpoint = checkpoint_dir / "latest.pt"

    print(f"device={device} model={args.model} output_dir={output_dir}")
    for epoch in range(1, args.epochs + 1):
        train_result = train_one_epoch(
            model, loaders.train, criterion, optimizer, device, len(loaders.classes)
        )
        val_result = evaluate(model, loaders.val, criterion, device, len(loaders.classes))
        if args.scheduler == "plateau":
            scheduler.step(val_result.accuracy)
        else:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        writer.add_scalar("loss/train", train_result.loss, epoch)
        writer.add_scalar("loss/val", val_result.loss, epoch)
        writer.add_scalar("accuracy/train", train_result.accuracy, epoch)
        writer.add_scalar("accuracy/val", val_result.accuracy, epoch)
        writer.add_scalar("lr", current_lr, epoch)
        append_metrics_csv(
            output_dir / "metrics.csv",
            {
                "epoch": epoch,
                "train_loss": train_result.loss,
                "train_accuracy": train_result.accuracy,
                "val_loss": val_result.loss,
                "val_accuracy": val_result.accuracy,
                "lr": current_lr,
            },
        )

        improved = val_result.accuracy > best_val_accuracy + args.min_delta
        if improved:
            best_val_accuracy = val_result.accuracy
            stale_epochs = 0
            save_checkpoint(
                best_checkpoint, model, optimizer, scheduler, epoch, best_val_accuracy, args
            )
        else:
            stale_epochs += 1

        save_checkpoint(
            latest_checkpoint, model, optimizer, scheduler, epoch, best_val_accuracy, args
        )

        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_result.loss:.4f} train_acc={train_result.accuracy:.4f} "
            f"val_loss={val_result.loss:.4f} val_acc={val_result.accuracy:.4f} "
            f"lr={current_lr:.2e} stale={stale_epochs}/{args.patience}"
        )

        if stale_epochs >= args.patience:
            print(f"early stopping at epoch {epoch}; best_val_acc={best_val_accuracy:.4f}")
            break

    checkpoint = torch.load(best_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test_result = evaluate(model, loaders.test, criterion, device, len(loaders.classes))
    write_confusion_csv(output_dir / "confusion_matrix.csv", test_result.confusion, loaders.classes)
    log_confusion_text(writer, "confusion_matrix/test", test_result.confusion, loaders.classes, 0)
    log_confusion_figure(writer, "confusion_matrix_figure/test", test_result.confusion, loaders.classes, 0)
    writer.add_scalar("accuracy/test", test_result.accuracy, 0)
    writer.add_scalar("loss/test", test_result.loss, 0)
    save_results(
        output_dir / "results.json",
        {
            "model": args.model,
            "best_epoch": int(checkpoint["epoch"]),
            "best_val_accuracy": float(checkpoint["best_val_accuracy"]),
            "test_loss": test_result.loss,
            "test_accuracy": test_result.accuracy,
            "best_checkpoint": str(best_checkpoint),
            "confusion_matrix": str(output_dir / "confusion_matrix.csv"),
            "tensorboard_enabled": tensorboard_enabled,
        },
    )
    writer.close()

    print(f"test_loss={test_result.loss:.4f} test_acc={test_result.accuracy:.4f}")
    print(f"best_checkpoint={best_checkpoint}")
    print(f"confusion_matrix={output_dir / 'confusion_matrix.csv'}")
    if tensorboard_enabled:
        print(f"tensorboard_logdir={tensorboard_dir}")
    else:
        print("tensorboard_logdir=skipped because tensorboard is not installed")


if __name__ == "__main__":
    main()
