# W1 Checklist

## Day 3-5: PyTorch CIFAR-10

- [x] Dataset / DataLoader: `src/cifar10_quickstart/data.py`
- [x] Model 定义: `src/cifar10_quickstart/models.py`
- [x] 简单 CNN: `SimpleCNN`
- [x] ResNet-18: `build_resnet18()`
- [x] 改进版 ResNet-18: `resnet18-regularized`
- [x] Training loop: `train_one_epoch()` / `evaluate()` / `main()`
- [x] Checkpoint: `checkpoints/best.pt` / `checkpoints/latest.pt`
- [x] Early stopping: `--patience`
- [x] LR 衰减: `ReduceLROnPlateau`
- [x] 准确率: `accuracy_from_confusion()`
- [x] 混淆矩阵: `confusion_matrix.csv`
- [x] TensorBoard 可视化: 安装 `tensorboard` 后自动启用
- [x] 曲线截图: `figures/learning_curves.png`
- [x] 结果截图: `figures/result_summary.png`
- [x] 混淆矩阵截图: `figures/confusion_matrix.png`

## Day 6-7: Vibe Coding & 实验管理

- [x] AI coding 工具建议: Cursor。原则是让 AI 写代码，但自己逐行读懂。
- [x] TensorBoard 实验记录: `SummaryWriter` 记录 loss、accuracy、lr、confusion matrix
- [x] 无 TensorBoard 降级: 自动保存 `config.json`、`metrics.csv`、`results.json`
- [x] 实验日志模板: `docs/EXPERIMENT_LOG_TEMPLATE.md`
- [x] 随机种子固定: `set_seed()` 中固定 `random`、`numpy`、`torch`
- [x] 数学短板自检:
  - 线性代数: SVD / PCA
  - 概率论: 贝叶斯 / 高斯
  - 优化: SGD / Adam

## W1 Deliverables

- [x] CIFAR-10 训练脚本: `train.py`
- [x] 训练代码包: `src/cifar10_quickstart/`
- [x] 环境配置文档: `docs/ENVIRONMENT.md`
- [x] 实验日志模板: `docs/EXPERIMENT_LOG_TEMPLATE.md`
- [x] 本地 git 仓库: 已初始化并完成初始提交
- [ ] GitHub 远程仓库: 创建 GitHub repo 后执行 remote / push

推送到 GitHub 的命令模板：

```powershell
git remote add origin https://github.com/<your-name>/<your-repo>.git
git branch -M main
git push -u origin main
```
