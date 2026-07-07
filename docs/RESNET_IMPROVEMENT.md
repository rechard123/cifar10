# ResNet-18 Improvement

## Problem

原始 ResNet-18 的训练结果：

```text
best_epoch: 46
best_val_accuracy: 0.9326
test_accuracy: 0.9249
```

后期现象：

```text
train_accuracy ≈ 0.9988
val_accuracy   ≈ 0.9308
```

训练集和验证集 gap 约 6.8%，属于明显过拟合。

## Changes

改进版实验名：

```text
resnet18-regularized
```

使用的策略：

- 更强数据增强：`AutoAugment(CIFAR10)`
- 输入遮挡增强：`RandomErasing(p=0.25)`
- 标签平滑：`CrossEntropyLoss(label_smoothing=0.1)`
- 更强权重衰减：`AdamW(weight_decay=0.001)`
- 平滑学习率衰减：`CosineAnnealingLR`

运行命令：

```powershell
cd D:\deeplearning\pytorch_cifar10_quickstart

C:\Users\rechard\anaconda3\envs\deepl\python.exe train.py `
  --model resnet18 `
  --run-name resnet18-regularized `
  --epochs 100 `
  --batch-size 128 `
  --val-size 5000 `
  --num-workers 0 `
  --lr 0.001 `
  --weight-decay 0.001 `
  --scheduler cosine `
  --eta-min 0.000001 `
  --label-smoothing 0.1 `
  --auto-augment `
  --random-erasing 0.25 `
  --patience 15 `
  --data-dir D:\deeplearning\pytorch_cifar10_quickstart\data\cifar-10-python `
  --output-dir D:\deeplearning\pytorch_cifar10_quickstart\runs\cifar10
```

## Result

| Run | Best Epoch | Best Val Accuracy | Test Accuracy | Notes |
|---|---:|---:|---:|---|
| `resnet18` | 46 | 0.9326 | 0.9249 | baseline |
| `resnet18-regularized` | 95 | 0.9526 | 0.9465 | improved |

提升：

```text
best_val_accuracy: +0.0200
test_accuracy:     +0.0216
```

改进版最后几轮：

```text
epoch 95:  train_acc=0.9625  val_acc=0.9526
epoch 100: train_acc=0.9609  val_acc=0.9518
```

训练集和验证集 gap 降到约 1%，过拟合明显缓解。

## Artifacts

```text
runs/cifar10/resnet18-regularized/
  config.json
  metrics.csv
  results.json
  confusion_matrix.csv
  checkpoints/best.pt
  checkpoints/latest.pt
  tensorboard/
  figures/
    learning_curves.png
    confusion_matrix.png
    result_summary.png
```

结论：

```text
改进版 ResNet-18 是当前更好的模型，应优先使用 runs/cifar10/resnet18-regularized/checkpoints/best.pt。
```
