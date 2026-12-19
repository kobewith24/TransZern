# Simulated Data Only

This directory implements the simulation-only baseline in Table 2. ZernikeNet uses the same file order as in simulation pretraining. The first 7,000 images in `ZernikeNet/datasets/` are used for training, the next 2,000 for validation and the remaining 1,000 are reserved for testing.

## Train and compare

Run these commands from the repository root.

```bash
python SimulatedDataOnly/train_sim_only.py
python SimulatedDataOnly/compare.py
```

The comparison requires both `SimulatedDataOnly/models/final_sim_only.pth` and `Joint/models/final_joint.pth`. It evaluates both models on the same 300 independent camera frames at one topological charge using paired brightness scaling. For fixed and raw scaling, follow the [brightness comparison](../Supplement/README.md#brightness-comparison).

## Results

For the paired ZR column in Table 2, use the **Per-mode RMSE (mean)** row of `SimulatedDataOnly/results/ablation_comparison.csv`. The script divides each non-piston coefficient error by that mode's sampling half-range, computes the RMSE across frames for each mode and averages the 14 RMSEs. Individual mode errors are saved in `SimulatedDataOnly/results/detailed_per_mode.csv`.
