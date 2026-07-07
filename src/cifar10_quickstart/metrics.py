from __future__ import annotations

import torch


@torch.no_grad()
def confusion_matrix(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    preds = preds.to(torch.int64).view(-1)
    targets = targets.to(torch.int64).view(-1)
    indices = targets * num_classes + preds
    matrix = torch.bincount(indices, minlength=num_classes * num_classes)
    return matrix.reshape(num_classes, num_classes)


def accuracy_from_confusion(matrix: torch.Tensor) -> float:
    total = matrix.sum().item()
    if total == 0:
        return 0.0
    return matrix.diag().sum().item() / total

