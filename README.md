<<<<<<< HEAD
# pytorch_cifar10_quickstart
=======
# PyTorch CIFAR-10 Quickstart

一个从零写完整流程的 CIFAR-10 分类小工程，覆盖：

- Dataset / DataLoader
- 简单 CNN 和 CIFAR-10 版 ResNet-18
- training loop、checkpoint、early stopping、LR 衰减
- 准确率和混淆矩阵评估
- TensorBoard 可视化

## 目录

```text
pytorch_cifar10_quickstart/
  requirements.txt
  pyproject.toml
  src/cifar10_quickstart/
    data.py      # CIFAR-10 Dataset / DataLoader / transforms
    models.py    # SimpleCNN / ResNet-18
    metrics.py   # confusion matrix / accuracy
    train.py     # train / eval / checkpoint / TensorBoard
```

## 安装

当前推荐使用你已有的 `deepl` 环境：

```powershell
cd D:\deeplearning\pytorch_cifar10_quickstart
C:\Users\rechard\anaconda3\envs\deepl\python.exe -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

如果要补齐 TensorBoard 可视化依赖：

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe -m pip install tensorboard
```

没有安装 `tensorboard` 时，训练仍会正常运行，并在输出目录保存 `config.json`、`metrics.csv`、`results.json` 和 `confusion_matrix.csv`；安装后会自动额外写入 TensorBoard 事件文件。

本地 CIFAR-10 数据集位置：

```text
D:\deeplearning\pytorch_cifar10_quickstart\data\cifar-10-python\cifar-10-batches-py
```

## 训练 SimpleCNN

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe train.py `
  --model simple-cnn `
  --epochs 30 `
  --batch-size 128 `
  --data-dir D:\deeplearning\pytorch_cifar10_quickstart\data\cifar-10-python
```

训练输出默认写入：

```text
runs/cifar10/simple-cnn/
  checkpoints/best.pt
  checkpoints/latest.pt
  config.json
  metrics.csv
  results.json
  confusion_matrix.csv
  figures/
  tensorboard/
```

## 训练 ResNet-18

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe train.py `
  --model resnet18 `
  --epochs 80 `
  --batch-size 128 `
  --lr 0.001 `
  --data-dir D:\deeplearning\pytorch_cifar10_quickstart\data\cifar-10-python
```

这里的 ResNet-18 做了 CIFAR-10 适配：

- 第一层卷积从 `7x7 stride=2` 改为 `3x3 stride=1`
- 移除初始 maxpool
- 最后一层改为 10 类输出

## 改进版 ResNet-18

原始 ResNet-18 后期出现明显过拟合：训练准确率接近 99.9%，验证准确率在 93% 左右平台化。改进版使用：

- `AutoAugment(CIFAR10)`
- `RandomErasing(p=0.25)`
- `CrossEntropyLoss(label_smoothing=0.1)`
- `AdamW(weight_decay=0.001)`
- `CosineAnnealingLR`

运行命令：

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe train.py `
  --model resnet18 `
  --run-name resnet18-regularized `
  --epochs 100 `
  --batch-size 128 `
  --lr 0.001 `
  --weight-decay 0.001 `
  --scheduler cosine `
  --eta-min 0.000001 `
  --label-smoothing 0.1 `
  --auto-augment `
  --random-erasing 0.25 `
  --patience 15 `
  --data-dir D:\deeplearning\pytorch_cifar10_quickstart\data\cifar-10-python `
  --output-dir runs/cifar10
```

当前结果：

| Run | Best Val Acc | Test Acc | 过拟合情况 |
|---|---:|---:|---|
| `resnet18` | 0.9326 | 0.9249 | 明显过拟合 |
| `resnet18-regularized` | 0.9526 | 0.9465 | 明显缓解 |

## TensorBoard

```powershell
tensorboard --logdir runs/cifar10/simple-cnn/tensorboard
```

打开命令行输出的本地地址即可查看：

- `loss/train`
- `loss/val`
- `accuracy/train`
- `accuracy/val`
- `accuracy/test`
- `lr`
- `confusion_matrix/test`
- `confusion_matrix_figure/test`

## 常用参数

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe train.py `
  --model simple-cnn `
  --data-dir D:\deeplearning\pytorch_cifar10_quickstart\data\cifar-10-python `
  --output-dir runs/cifar10 `
  --epochs 30 `
  --batch-size 128 `
  --lr 0.001 `
  --weight-decay 0.0005 `
  --patience 8 `
  --lr-patience 3 `
  --lr-factor 0.5
```

参数说明：

- `--model`: `simple-cnn` 或 `resnet18`
- `--val-size`: 从 CIFAR-10 训练集划出多少张做验证集，默认 `5000`
- `--patience`: 验证准确率连续多少轮不提升后 early stopping
- `--lr-patience`: 验证准确率连续多少轮不提升后触发 LR 衰减
- `--lr-factor`: LR 衰减倍率
- `--min-delta`: 判断验证准确率提升的最小幅度

## 对应 checklist

- Dataset / DataLoader: `src/cifar10_quickstart/data.py`
- Model 定义: `src/cifar10_quickstart/models.py`
- Training loop: `src/cifar10_quickstart/train.py`
- checkpoint: `save_checkpoint()`，输出 `best.pt` 和 `latest.pt`
- early stopping: `stale_epochs >= patience`
- LR 衰减: `ReduceLROnPlateau`
- 评估准确率: `evaluate()` + `accuracy_from_confusion()`
- 混淆矩阵: `confusion_matrix()` + `confusion_matrix.csv`
- TensorBoard: `SummaryWriter`，记录 loss/accuracy/LR 和混淆矩阵文本与图片
- 曲线和结果截图: `export_figures.py` 导出 `figures/*.png`

## 导出曲线和结果截图

训练结束后运行：

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe export_figures.py `
  D:\deeplearning\pytorch_cifar10_quickstart\runs\cifar10\simple-cnn `
  D:\deeplearning\pytorch_cifar10_quickstart\runs\cifar10\resnet18
```

每个实验会生成：

- `figures/learning_curves.png`
- `figures/confusion_matrix.png`
- `figures/result_summary.png`

## W1 交付物

- CIFAR-10 训练脚本：`train.py` + `src/cifar10_quickstart/`
- 环境配置文档：`docs/ENVIRONMENT.md`
- 实验日志模板：`docs/EXPERIMENT_LOG_TEMPLATE.md`
- W1 checklist：`docs/W1_CHECKLIST.md`
- 运行输出：`runs/<实验名>/<模型名>/`
>>>>>>> b07c0aa (Add CIFAR-10 PyTorch quickstart)
