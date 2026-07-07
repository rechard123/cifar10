# GitHub Setup

本地仓库已经初始化并完成初始提交。

当前提交：

```text
b07c0aa Add CIFAR-10 PyTorch quickstart
```

创建 GitHub 远程仓库后，在项目目录运行：

```powershell
cd D:\deeplearning\pytorch_cifar10_quickstart
git remote add origin https://github.com/<your-name>/<your-repo>.git
git branch -M main
git push -u origin main
```

如果 Git 提示 `safe.directory`，可执行：

```powershell
git config --global --add safe.directory D:/deeplearning/pytorch_cifar10_quickstart
```
