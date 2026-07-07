# Environment

推荐环境：

```text
C:\Users\rechard\anaconda3\envs\deepl
```

已验证的核心包：

```text
python      3.10.20
torch       2.12.1+cu126
torchvision 0.27.1+cu126
matplotlib  3.10.9
numpy       2.2.6
```

检查命令：

```powershell
cd D:\deeplearning\pytorch_cifar10_quickstart
C:\Users\rechard\anaconda3\envs\deepl\python.exe -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

当前环境缺 `tensorboard` 时仍可训练，只是不写 TensorBoard 事件文件。需要 TensorBoard 可视化时执行：

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe -m pip install tensorboard
```

数据集路径：

```text
D:\deeplearning\pytorch_cifar10_quickstart\data\cifar-10-python\cifar-10-batches-py
```

训练 SimpleCNN：

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe train.py `
  --model simple-cnn `
  --epochs 30 `
  --batch-size 128 `
  --data-dir D:\deeplearning\pytorch_cifar10_quickstart\data\cifar-10-python
```

训练 ResNet-18：

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe train.py `
  --model resnet18 `
  --epochs 80 `
  --batch-size 128 `
  --lr 0.001 `
  --data-dir D:\deeplearning\pytorch_cifar10_quickstart\data\cifar-10-python
```

查看 TensorBoard：

```powershell
tensorboard --logdir runs/cifar10/simple-cnn/tensorboard
```

导出曲线和结果截图：

```powershell
C:\Users\rechard\anaconda3\envs\deepl\python.exe export_figures.py `
  D:\deeplearning\pytorch_cifar10_quickstart\runs\cifar10\simple-cnn `
  D:\deeplearning\pytorch_cifar10_quickstart\runs\cifar10\resnet18
```
