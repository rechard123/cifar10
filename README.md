# PyTorch CIFAR-10

一个完整的 CIFAR-10 图像分类训练工程，包含数据加载、模型定义、训练循环、checkpoint、early stopping、学习率调度、评估、混淆矩阵、TensorBoard 和实验截图导出。

当前仓库目录：

```text
D:\deeplearning\pytorch_cifar10
```

## 结果概览

| Run | Model | Best Epoch | Best Val Acc | Test Acc | 结论 |
|---|---|---:|---:|---:|---|
| `simple-cnn` | SimpleCNN | 28 | 0.8392 | 0.8363 | 简单 CNN baseline |
| `resnet18` | ResNet-18 | 46 | 0.9326 | 0.9249 | 原始 ResNet，后期明显过拟合 |
| `resnet18-regularized` | ResNet-18 | 95 | 0.9526 | 0.9465 | 当前推荐模型，过拟合明显缓解 |

推荐模型：

```text
runs/cifar10/resnet18-regularized/checkpoints/best.pt
```

## 目录结构

```text
pytorch_cifar10/
  train.py                     # 训练入口，直接 python train.py
  export_figures.py            # 图片导出入口，直接 python export_figures.py
  requirements.txt
  pyproject.toml
  README.md
  src/
    cifar10/
      __init__.py
      data.py                  # CIFAR-10 Dataset / DataLoader / transforms
      models.py                # SimpleCNN / ResNet-18
      metrics.py               # accuracy / confusion matrix
      train.py                 # 训练、验证、checkpoint、TensorBoard
      export_figures.py        # 曲线、混淆矩阵、结果摘要导出
  data/                        # 本地 CIFAR-10 数据，已被 .gitignore 忽略
  runs/                        # 训练输出，已被 .gitignore 忽略
```

`.gitignore` 已忽略：

```text
data/
runs/
__pycache__/
```

所以 GitHub 上默认只保存代码和文档，不上传数据集、checkpoint、TensorBoard 日志和训练截图。

## 环境

推荐在 VS Code 终端运行：

```powershell
cd D:\deeplearning\pytorch_cifar10
conda activate deepl
```

如果 `conda activate deepl` 不生效，就使用完整 Python 路径：

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe train.py --help
```

检查 PyTorch 和 CUDA：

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

## 数据集

本地 CIFAR-10 数据路径：

```text
D:\deeplearning\pytorch_cifar10\data\cifar-10-python\cifar-10-batches-py
```

训练命令里的 `--data-dir` 可以传下面任意一个，代码会自动识别：

```text
D:\deeplearning\pytorch_cifar10\data
D:\deeplearning\pytorch_cifar10\data\cifar-10-python
```

## 训练 SimpleCNN

可以使用统一入口：

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe main.py train `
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
  --data-dir D:\deeplearning\pytorch_cifar10\data\cifar-10-python `
  --output-dir D:\deeplearning\pytorch_cifar10\runs\cifar10
```

也可以直接使用训练入口：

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
  --data-dir D:\deeplearning\pytorch_cifar10\data\cifar-10-python `
  --output-dir D:\deeplearning\pytorch_cifar10\runs\cifar10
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
  --data-dir D:\deeplearning\pytorch_cifar10\data\cifar-10-python `
  --output-dir D:\deeplearning\pytorch_cifar10\runs\cifar10
```

ResNet-18 针对 CIFAR-10 做了三处调整：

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
  --data-dir D:\deeplearning\pytorch_cifar10\data\cifar-10-python `
  --output-dir D:\deeplearning\pytorch_cifar10\runs\cifar10
```

改进结果：

```text
best_epoch:        95
best_val_accuracy: 0.9526
test_accuracy:     0.9465
```

相比原始 ResNet-18：

```text
best_val_accuracy: +0.0200
test_accuracy:     +0.0216
```

## 输出文件

每次实验输出到：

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

重复使用同一个 `--run-name` 时，脚本会覆盖当前 run 的 `metrics.csv`、`results.json` 和 `confusion_matrix.csv`，避免新曲线混入旧实验。想保留历史实验时，换一个新的 `--run-name`。

## 导出曲线和结果截图

训练结束后运行：

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe main.py export `
  D:\deeplearning\pytorch_cifar10\runs\cifar10\simple-cnn `
  D:\deeplearning\pytorch_cifar10\runs\cifar10\resnet18 `
  D:\deeplearning\pytorch_cifar10\runs\cifar10\resnet18-regularized
```

或者直接使用导出入口：

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe export_figures.py `
  D:\deeplearning\pytorch_cifar10\runs\cifar10\simple-cnn `
  D:\deeplearning\pytorch_cifar10\runs\cifar10\resnet18 `
  D:\deeplearning\pytorch_cifar10\runs\cifar10\resnet18-regularized
```

每个 run 会生成：

```text
figures/learning_curves.png
figures/confusion_matrix.png
figures/result_summary.png
```

## TensorBoard

查看所有实验：

```powershell
tensorboard --logdir D:\deeplearning\pytorch_cifar10\runs\cifar10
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

在 VS Code 终端进入仓库目录：

```powershell
cd D:\deeplearning\pytorch_cifar10
git status
```

如果还没有推送成功：

```powershell
git branch -M main
git pull --rebase origin main
git push -u origin main
```

如果远程仓库只有 GitHub 自动生成的 README，且你确认远程内容不重要，可以覆盖远程：

```powershell
git push -u origin main --force-with-lease
```

如果 Git 访问 GitHub 失败，检查代理：

```powershell
git config --global -l
Test-NetConnection github.com -Port 443
Test-NetConnection 127.0.0.1 -Port 10809
Test-NetConnection 127.0.0.1 -Port 7890
```

清掉不可用代理：

```powershell
git config --global --unset http.proxy
git config --global --unset https.proxy
git ls-remote origin
```

或改成实际可用端口：

```powershell
git config --global http.proxy http://127.0.0.1:7890
git config --global https.proxy http://127.0.0.1:7890
git ls-remote origin
```

## Checklist 对应关系

- Dataset / DataLoader: `src/cifar10/data.py`
- Model 定义: `src/cifar10/models.py`
- Training loop: `src/cifar10/train.py`
- checkpoint: `checkpoints/best.pt` 和 `checkpoints/latest.pt`
- early stopping: `--patience`
- LR 衰减: `ReduceLROnPlateau` 或 `CosineAnnealingLR`
- 准确率: `accuracy_from_confusion()`
- 混淆矩阵: `confusion_matrix.csv` 和 `figures/confusion_matrix.png`
- TensorBoard: `SummaryWriter`
- 曲线和结果截图: `export_figures.py`
