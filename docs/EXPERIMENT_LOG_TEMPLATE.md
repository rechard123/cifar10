# Experiment Log Template

## Basic Info

- Date:
- Run name:
- Code version / commit:
- Model: `simple-cnn` / `resnet18`
- Dataset: CIFAR-10
- Data path: `D:\deeplearning\pytorch_cifar10_quickstart\data\cifar-10-python`

## Config

```text
seed:
epochs:
batch_size:
lr:
weight_decay:
val_size:
patience:
lr_patience:
lr_factor:
```

训练脚本会自动保存：

- `config.json`: 本次超参数、设备、PyTorch 版本
- `metrics.csv`: 每个 epoch 的 loss、accuracy、lr
- `results.json`: best epoch、best val accuracy、test accuracy
- `confusion_matrix.csv`: 测试集混淆矩阵
- `checkpoints/best.pt`: 最佳验证集 checkpoint
- `checkpoints/latest.pt`: 最新 checkpoint

## Curves / Screenshots

- Learning curves: `figures/learning_curves.png`
- Confusion matrix: `figures/confusion_matrix.png`
- Result summary: `figures/result_summary.png`
- TensorBoard screenshot:

## Result

```text
best_epoch:
best_val_accuracy:
test_loss:
test_accuracy:
```

## Conclusion

- 这次实验验证了什么：
- 主要问题：
- 下一步修改：
