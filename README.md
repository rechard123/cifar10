# PyTorch CIFAR-10 Quickstart

一个完整的 CIFAR-10 图像分类训练工程，覆盖 Dataset / DataLoader、模型定义、训练循环、checkpoint、early stopping、LR 衰减、评估、混淆矩阵、TensorBoard 和实验截图导出。

## 当前最好结果

| Run | Model | Best Epoch | Best Val Acc | Test Acc | 说明 |
|---|---|---:|---:|---:|---|
| `simple-cnn` | SimpleCNN | 28 | 0.8392 | 0.8363 | 简单 CNN baseline |
| `resnet18` | ResNet-18 | 46 | 0.9326 | 0.9249 | 原始 ResNet，后期明显过拟合 |
| `resnet18-regularized` | ResNet-18 | 95 | 0.9526 | 0.9465 | 当前推荐模型，过拟合明显缓解 |

当前推荐使用：

```text
runs/cifar10/resnet18-regularized/checkpoints/best.pt
```

## 项目结构

```text
pytorch_cifar10_quickstart/
  train.py                         # 根目录训练入口
  export_figures.py                # 根目录截图导出入口
  requirements.txt
  pyproject.toml
  src/cifar10_quickstart/
    data.py                        # CIFAR-10 Dataset / DataLoader / transforms
    models.py                      # SimpleCNN / ResNet-18
    metrics.py                     # accuracy / confusion matrix
    train.py                       # 训练、验证、checkpoint、TensorBoard
    export_figures.py              # 曲线、混淆矩阵、结果摘要导出
  docs/
    ENVIRONMENT.md
    EXPERIMENT_LOG_TEMPLATE.md
    GITHUB_SETUP.md
    RESNET_IMPROVEMENT.md
    W1_CHECKLIST.md
```

`data/` 和 `runs/` 已写入 `.gitignore`，不会提交到 GitHub。

## 环境

推荐直接在 VS Code 终端运行：

```powershell
cd D:\deeplearning\pytorch_cifar10_quickstart
conda activate deepl
```

如果 `conda activate deepl` 不生效，就使用完整 Python 路径：

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe train.py --help
```

验证 PyTorch 和 CUDA：

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

已验证环境：

```text
python      3.10.20
torch       2.12.1+cu126
torchvision 0.27.1+cu126
CUDA        True
```

本地 CIFAR-10 数据路径：

```text
D:\deeplearning\pytorch_cifar10_quickstart\data\cifar-10-python\cifar-10-batches-py
```

代码会自动识别这两种 `--data-dir`：

```text
D:\deeplearning\pytorch_cifar10_quickstart\data
D:\deeplearning\pytorch_cifar10_quickstart\data\cifar-10-python
```

## 训练 SimpleCNN

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe train.py `
  --model simple-cnn `
  --run-name simple-cnn `
  --epochs 30 `
  --batch-size 128 `
  --val-size 5000 `
  --num-workers 0 `
  --lr 0.001 `
  --weight-decay 0.0005 `
  --scheduler plateau `
  --patience 8 `
  --data-dir D:\deeplearning\pytorch_cifar10_quickstart\data\cifar-10-python `
  --output-dir D:\deeplearning\pytorch_cifar10_quickstart\runs\cifar10
```

## 训练原始 ResNet-18

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe train.py `
  --model resnet18 `
  --run-name resnet18 `
  --epochs 80 `
  --batch-size 128 `
  --val-size 5000 `
  --num-workers 0 `
  --lr 0.001 `
  --weight-decay 0.0005 `
  --scheduler plateau `
  --patience 8 `
  --data-dir D:\deeplearning\pytorch_cifar10_quickstart\data\cifar-10-python `
  --output-dir D:\deeplearning\pytorch_cifar10_quickstart\runs\cifar10
```

ResNet-18 已针对 CIFAR-10 修改：

- 第一层卷积从 `7x7 stride=2` 改为 `3x3 stride=1`
- 移除初始 maxpool
- 最后一层改为 10 类输出

## 训练改进版 ResNet-18

原始 ResNet-18 后期过拟合明显：

```text
train_acc ≈ 0.9988
val_acc   ≈ 0.9308
```

改进版使用：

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

改进版结果：

```text
best_epoch:        95
best_val_accuracy: 0.9526
test_accuracy:     0.9465
```

## 输出文件

每次实验会写入：

```text
runs/cifar10/<run-name>/
  config.json
  metrics.csv
  results.json
  confusion_matrix.csv
  checkpoints/
    best.pt
    latest.pt
  tensorboard/
  figures/
    learning_curves.png
    confusion_matrix.png
    result_summary.png
```

说明：

- `best.pt`: 验证集准确率最高的 checkpoint，推理或继续实验优先用这个
- `latest.pt`: 最后一轮 checkpoint
- `metrics.csv`: 每个 epoch 的 loss、accuracy、lr
- `results.json`: 最终测试集结果
- `confusion_matrix.csv`: 测试集混淆矩阵原始计数
- `figures/*.png`: 可直接放进实验日志或 README 的截图

如果重复使用同一个 `--run-name`，脚本会覆盖当前 run 的 `metrics.csv`、`results.json` 和 `confusion_matrix.csv`，避免曲线混入旧实验。想保留历史实验时，换一个新的 `--run-name`。

## 导出曲线和结果截图

训练结束后运行：

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe export_figures.py `
  D:\deeplearning\pytorch_cifar10_quickstart\runs\cifar10\simple-cnn `
  D:\deeplearning\pytorch_cifar10_quickstart\runs\cifar10\resnet18 `
  D:\deeplearning\pytorch_cifar10_quickstart\runs\cifar10\resnet18-regularized
```

会生成：

```text
figures/learning_curves.png
figures/confusion_matrix.png
figures/result_summary.png
```

## TensorBoard

查看所有实验：

```powershell
tensorboard --logdir D:\deeplearning\pytorch_cifar10_quickstart\runs\cifar10
```

打开终端输出的地址，通常是：

```text
http://localhost:6006
```

TensorBoard 中包含：

- `loss/train`
- `loss/val`
- `accuracy/train`
- `accuracy/val`
- `accuracy/test`
- `lr`
- `confusion_matrix/test`
- `confusion_matrix_figure/test`

## 参数速查

| 参数 | 说明 |
|---|---|
| `--model` | `simple-cnn` 或 `resnet18` |
| `--run-name` | 输出目录名，避免覆盖旧实验 |
| `--data-dir` | CIFAR-10 数据目录 |
| `--output-dir` | 实验输出根目录 |
| `--epochs` | 最大训练轮数 |
| `--batch-size` | batch size |
| `--lr` | 初始学习率 |
| `--weight-decay` | AdamW 权重衰减 |
| `--scheduler` | `plateau` 或 `cosine` |
| `--patience` | early stopping 容忍轮数 |
| `--lr-patience` | plateau scheduler 的 LR 衰减容忍轮数 |
| `--lr-factor` | plateau scheduler 的 LR 衰减倍率 |
| `--label-smoothing` | 交叉熵标签平滑 |
| `--auto-augment` | 启用 CIFAR-10 AutoAugment |
| `--random-erasing` | RandomErasing 概率，范围 0 到 1 |
| `--seed` | 随机种子，默认 42 |

## GitHub 推送

本地仓库已经有提交。第一次推送时，在 VS Code 终端运行：

```powershell
cd D:\deeplearning\pytorch_cifar10_quickstart
git status
git branch -M main
git pull --rebase origin main
git push -u origin main
```

如果远程仓库只有 GitHub 自动生成的 README，也可以在确认远程内容不重要后使用：

```powershell
git push -u origin main --force-with-lease
```

如果 Git 访问 GitHub 失败，先检查代理：

```powershell
git config --global -l
Test-NetConnection github.com -Port 443
Test-NetConnection 127.0.0.1 -Port 10809
Test-NetConnection 127.0.0.1 -Port 7890
```

如果 Git 代理端口不可用，清掉代理后再试直连：

```powershell
git config --global --unset http.proxy
git config --global --unset https.proxy
git ls-remote origin
```

如果使用代理，把端口改成实际可用端口，例如：

```powershell
git config --global http.proxy http://127.0.0.1:7890
git config --global https.proxy http://127.0.0.1:7890
git ls-remote origin
```

## Checklist 对应关系

- Dataset / DataLoader: `src/cifar10_quickstart/data.py`
- Model 定义: `src/cifar10_quickstart/models.py`
- Training loop: `src/cifar10_quickstart/train.py`
- checkpoint: `checkpoints/best.pt` 和 `checkpoints/latest.pt`
- early stopping: `--patience`
- LR 衰减: `ReduceLROnPlateau` 或 `CosineAnnealingLR`
- 准确率: `accuracy_from_confusion()`
- 混淆矩阵: `confusion_matrix.csv` 和 `figures/confusion_matrix.png`
- TensorBoard: `SummaryWriter`
- 曲线和结果截图: `export_figures.py`

