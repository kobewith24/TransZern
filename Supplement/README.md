# Offline experiments for TransZern

[Project overview](../README.md)

The four experiments use topological charge 20. Brightness comparisons, fine-tuning and loss-weight sensitivity use recorded camera frames. OAM recovery is a numerical propagation estimate using the predicted errors for those frames. A prediction for a new SLM command cannot establish the intensity that a physical camera would measure after applying it.

## Input layout

Run commands from the project root, with the dependencies in [requirements.txt](requirements.txt). Use original, unscaled 400 × 400, 8-bit PNGs. Match files by their final underscore-separated sample ID. Supply a single row of 15 coefficients in radians per CSV in the original storage order, with a zero piston at index 0. Pass `--allow-14` only for files that omit the piston.

```text
ConvertNet/datasets/real_intensity/     calibration ordering anchor
Joint/datasets/real_intensity/          1,000 calibration camera frames
Joint/datasets/sim_intensity/           corresponding simulation targets
Joint/datasets/csv/                     calibration command coefficients
Joint/independent_test/real_intensity/  300 independent camera frames
Joint/independent_test/csv/             independent commands for offline evaluation
Joint/independent_test/sim_intensity/   required for the paired diagnostic only
Joint/models/best_z.pth                 simulation-pretrained regressor
Joint/models/final_joint.pth            original full model
ExperimentalDataOnly/models/final_direct.pth
SimulatedDataOnly/models/final_sim_only.pth
WithoutPretraining/models/final_joint.pth
```

The first 700 lexicographically sorted calibration frames form the training split. The next 200 provide validation and the last 100 test translation. The independent frames have a separate acquisition. When the ordering anchor is absent, the calibration directory determines the order. Run `prepare` to check the split, IDs, file hashes and coefficient ranges. Use `--data-root` and `--weights-root` for other storage locations.

## Run the pipeline

```bash
python -B Supplement/run.py prepare --device cpu
python -B Supplement/run.py all --smoke --device cpu
python -B -u Supplement/run.py all --device cuda:0 --models full experimental scratch simulated --protocols fixed raw paired
```

The smoke run uses 8/4/2 calibration pairs, four test frames and one epoch per stage. It writes to a separate `smoke/` directory. Use these outputs only to test the installation. The full run requires all listed inputs. CPU execution is supported. Use `--help` to see the full set of options.

The default run directory is `Supplement/runs/l20_seed2026/`. Use a new `--out` when changing code, data, initial weights or settings. Use the same run directory for dependent stages. Each run records source hashes, software versions, the calibration split and model identifiers.

## Brightness comparison

```bash
python -B Supplement/run.py brightness --models full experimental scratch simulated --protocols fixed raw paired
```

The model key `experimental` selects **ZernikeNet from scratch** in Table 2. It uses camera images and coefficient labels, with paired simulations for brightness scaling. The key `scratch` selects the joint model trained from scratch. Existing command-line keys and checkpoint paths are unchanged.

The same checkpoint is evaluated under each protocol. Fixed scaling uses the mean of the training simulation means. Raw uses the captured grayscale divided by 255. The optional paired diagnostic uses a simulation based on the test command, which makes it unsuitable for unknown aberrations. The program evaluates fixed and raw before loading any paired test brightness and joins test labels after inference. To omit paired test inputs entirely, pass `--protocols fixed raw` and leave out the test simulation folder.

ZR is the mean of 14 per-mode normalized RMSEs over frames. See `brightness/comparison.csv` and each model and protocol's `rmse_per_mode.csv` for the results.

## Matched fine-tuning

Use the same simulation-pretrained ZernikeNet checkpoint, fixed brightness reference and data split for all three seeds (700 training, 200 validation and 300 independent test frames). Run both branches for each seed. The default `--best-z` lookup uses `Joint/models/best_z.pth` when available. If selecting a different path, pass the same `--best-z` to all three commands.

```bash
python -B -u Supplement/run.py finetune --seed 2026 --device cuda:0
python -B -u Supplement/run.py finetune --seed 3026 --device cuda:0
python -B -u Supplement/run.py finetune --seed 4026 --device cuda:0
```

Each seed has its own default directory, `Supplement/runs/l20_seed<seed>/`. The `all` command above already includes seed 2026. A completed, verified stage in that directory is reused. To start fresh, use a separate, empty `--out` for each seed and use that same directory for the dependent analyses.

The direct branch adapts ZernikeNet to camera inputs. For each seed the full branch pretrains a new ConvertNet with fixed brightness calibration. It then runs Phase 1 for 20 epochs with the regressor parameters frozen, followed by 40 joint epochs. Both regressors receive 40 epochs of parameter updates in the same minibatch order within each seed.

### Comparing the three runs

Read `zr` for `direct` and `full` from each seed's `finetune/comparison.csv`. Check `finetune/design.json` for the seed, the ZernikeNet checkpoint hash and the calibration split. For each seed, subtract the full model's ZR from the direct model's ZR. Compute the mean and sample standard deviation (`ddof=1`) of the three differences. Use the same convention for each model's three ZR values.

The first comparison (seed 2026) gave 0.073 for direct fine-tuning and 0.061 for TransZern. The three-seed summary includes this run once. The reported within-seed reductions are 0.012, 0.011 and 0.015 in seed order. The optional analysis in `finetune/paired_bootstrap.json` resamples test frames within one run. The SD in Section 3.4.1 measures variation across training seeds.

### Camera-only inference

For inference on a folder of camera images alone, provide the fixed calibration and the corresponding trained model.

```bash
python -B Supplement/run.py predict --camera-dir /path/to/camera_pngs \
  --calibration-json Supplement/runs/l20_seed2026/calibration.json \
  --checkpoint Supplement/runs/l20_seed2026/training/full/final.pth \
  --out Supplement/runs/camera_only
```

## OAM recovery

Table 1 uses only the matched TransZern run for seed 2026. The following command uses its default output directory.

```bash
python -B Supplement/run.py oam --seed 2026 --device cpu
```

By default the input is `finetune/full/predictions.csv`. For each sample, subtract the predicted coefficients from the commanded coefficients in radians. Propagate the ideal, aberrated and residual fields, normalize each spectrum over modes 0 through 40, then aggregate the mode-20 fraction over frames. The primary and legacy settings must share the prediction-file hash. The legacy setting here still uses the predicted residuals. The [standalone OAM example](../OAM/README.md) uses a different source of errors.

Each variant writes `oam_summary.csv` (mean and population SD for Table 1), `mean_spectrum.csv` (41 modes) and `oam.csv` (per frame).

### Checking the denominator

For the ideal-field check in Sec. 3.3, run this on CPU without images, coefficients or trained weights.

```bash
python -B Supplement/check_oam_band.py
```

The command prints aggregate CSV. It propagates one ideal field per method. `coverage_mean` is the power in modes 0–40 divided by the sum over all 400 angular FFT bins on the same radial grid. `P20_band_mean` and `P20_all_mean` use these two denominators, respectively. Table 1 uses the first for all three states.

| Ideal field | Coverage of modes 0–40 | Mode 20 within 0–40 | Mode 20 across all 400 bins |
|---|---:|---:|---:|
| Primary | 99.47% | 0.9986 | 0.9933 |
| Legacy | 99.16% | 0.9890 | 0.9807 |

The primary calculation samples the half-open angular interval [0, 2π). The legacy calculation includes both endpoints. The values above apply only to the ideal fields.

To extend the check to the aberrated and corrected fields, optionally supply an existing matched run with 300 predictions in `finetune/full/predictions.csv`.

```bash
python -B Supplement/check_oam_band.py --run Supplement/runs/l20_seed2026
```

The check reads the existing files without writing to the run directory. It verifies the prediction hash against any saved OAM settings. Each ratio is computed per frame before averaging. `coverage_min` is the smallest retained fraction, `mean_difference` is the average of the band fraction minus the all-bin fraction, and SD uses the population convention. The optional all-bin results for measured-frame predictions are outside the scope of Table 1.

## Validation sensitivity

```bash
python -B -u Supplement/run.py sensitivity --device cuda:0
```

For Table 3, each of the six loss settings was evaluated once. The six configurations start from the same Phase 1 checkpoint. The sweep varies one weight at a time with the coefficient loss weight fixed at 1. The default configuration can reuse the full branch from matched fine-tuning. Each comparison uses the same 200 validation frames and the final epoch. The coefficient error and the unweighted conversion MSE are different metrics.

| Case | Conversion weight | Regularizer weight |
|---|---:|---:|
| default | 1 | 0.001 |
| c_half | 0.5 | 0.001 |
| c_double | 2 | 0.001 |
| r_low | 1 | 0.0001 |
| r_high | 1 | 0.01 |
| r_zero | 1 | 0 |

Use `case`, `val_zr` and `val_convert_mse` from `sensitivity/sensitivity.csv` to construct Table 3. Keep full precision until presentation. Differences across settings do not quantify variation across random seeds.

## Result storage

`python -B Supplement/run.py pack` builds a local summary ZIP after the individual experiments. The `all` command already runs this step. The archive includes aggregate statistics and run settings. It excludes checkpoints, original images, per-frame predictions and per-frame OAM values. Keep all run folders private.
