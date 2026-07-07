from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms


CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


@dataclass(frozen=True)
class DataLoaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    classes: tuple[str, ...]


def resolve_cifar10_root(data_dir: str | Path) -> Path:
    data_dir = Path(data_dir)
    if (data_dir / "cifar-10-batches-py").is_dir():
        return data_dir
    nested_root = data_dir / "cifar-10-python"
    if (nested_root / "cifar-10-batches-py").is_dir():
        return nested_root
    return data_dir


def build_transforms(
    auto_augment: bool = False,
    random_erasing: float = 0.0,
) -> tuple[transforms.Compose, transforms.Compose]:
    if not 0 <= random_erasing <= 1:
        raise ValueError("--random-erasing must be between 0 and 1.")

    train_steps = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
    ]
    if auto_augment:
        train_steps.append(transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10))
    train_steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    if random_erasing > 0:
        train_steps.append(
            transforms.RandomErasing(
                p=random_erasing,
                scale=(0.02, 0.20),
                ratio=(0.3, 3.3),
                value="random",
            )
        )

    train_transform = transforms.Compose(train_steps)
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    return train_transform, eval_transform


def build_dataloaders(
    data_dir: str | Path,
    batch_size: int,
    val_size: int = 5_000,
    num_workers: int = 2,
    seed: int = 42,
    auto_augment: bool = False,
    random_erasing: float = 0.0,
) -> DataLoaders:
    data_dir = resolve_cifar10_root(data_dir)
    train_transform, eval_transform = build_transforms(
        auto_augment=auto_augment,
        random_erasing=random_erasing,
    )

    full_train = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transform,
    )
    val_base = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=False,
        transform=eval_transform,
    )
    test_set = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=eval_transform,
    )

    train_size = len(full_train) - val_size
    if train_size <= 0:
        raise ValueError(f"--val-size must be smaller than the train set size ({len(full_train)}).")

    generator = torch.Generator().manual_seed(seed)
    train_split, val_split = random_split(full_train, [train_size, val_size], generator=generator)
    train_subset = Subset(full_train, train_split.indices)
    val_subset = Subset(val_base, val_split.indices)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return DataLoaders(train=train_loader, val=val_loader, test=test_loader, classes=CIFAR10_CLASSES)
