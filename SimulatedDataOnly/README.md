# Simulated Data Only

本目录实现论文表 1 的纯仿真训练基线。ZernikeNet 使用 `ZernikeNet/datasets` 中的仿真图和系数，按与回归器预训练相同的排序取 7,000 个训练样本和 2,000 个验证样本。其余 1,000 个仿真样本保留用于测试。

在项目根目录运行：

```shell
python SimulatedDataOnly/train_sim_only.py
python SimulatedDataOnly/compare.py
```

比较程序读取 `SimulatedDataOnly/models/final_sim_only.pth` 和 `Joint/models/final_joint.pth`，在同一荷数的 300 个独立实验样本上评分。对每个非活塞模式，先用该模式的采样半宽归一化系数误差，再对全部样本求 RMSE，最后平均 14 个逐模 RMSE。结果保存在 `SimulatedDataOnly/results/`。
