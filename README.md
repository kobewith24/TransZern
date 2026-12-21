# TransZern

Code for the manuscript *TransZern: single-shot sensorless wavefront correction for vortex beams via domain translation* (submitted to Optics Express).

ConvertNet maps a measured vortex-beam intensity image into the simulation domain. ZernikeNet regresses 14 non-piston Zernike coefficients from that image. The networks are pretrained separately and fine-tuned together. The simulated input is a Gaussian envelope with a soft aperture and a helical phase.

To resume training, use the same code revision that created the run. The runner checks source hashes before writing to an existing output directory.

## Where to start

For the fixed-reference experiments, see the [supplementary guide](Supplement/README.md). Run the commands from the repository root. The experimental datasets, simulated datasets and trained weights are available from the corresponding authors upon reasonable request. This repository contains the source code only.

| Analysis | Entry point | Output |
|---|---|---|
| Sec. 3.3, ideal-field normalization | `python -B Supplement/check_oam_band.py` | Aggregate CSV on stdout, no weights or data required |
| Table 1, Sec. 3.3, predicted-residual OAM | `python -B Supplement/run.py oam --seed 2026` after matched fine-tuning | `oam/{primary,legacy}/oam_summary.csv` |
| Table 2, four existing models | `python -B Supplement/run.py brightness --models full experimental scratch simulated --protocols paired fixed raw` | `brightness/comparison.csv` |
| Sec. 3.4.1, matched fine-tuning | [Run both methods for three seeds](Supplement/README.md#matched-fine-tuning) | One `finetune/comparison.csv` per seed |
| Table 3, six loss settings | `python -B Supplement/run.py sensitivity` | `sensitivity/sensitivity.csv` |
| Table 4, separate charge-specific models | `python Joint/test.py` once per trained charge | Paired coefficient evaluation only |
| Single-frame deployment check | `python -B Supplement/run.py predict` | `camera_only/camera_only.csv` |

At inference, **fixed** uses one brightness scalar computed from the 700 training simulations. **Raw** divides the 8-bit grayscale values by 255. Both use the captured image as their only sample-specific input. The **paired** protocol scales each image using a simulation generated from its programmed aberration. That reference is unavailable for an unknown aberration. The original paired error of 0.052 at charge 20 belongs to this diagnostic protocol.

Table 2 changes only the input scaling of each existing model at inference. TransZern has a normalized coefficient error (ZR) of 0.060 with fixed scaling in that comparison.

Section 3.4.1 uses fixed calibration throughout training and testing. Across seeds 2026, 3026 and 4026, ZR was 0.075 ± 0.002 for direct fine-tuning and 0.062 ± 0.002 for TransZern (mean ± sample SD). The reduction in ZR (direct minus TransZern) was 0.013 ± 0.002 across the three seeds.

Table 1 uses the TransZern predictions from seed 2026 (ZR 0.061) on the 300 held-out frames. This run is one of the three in Section 3.4.1. Table 3 reports one run per loss setting on 200 validation frames. All post-correction camera measurements used SLM commands computed with paired brightness scaling.

### Propagation and OAM

The simulator propagates from the SLM phase screen to a reference plane 300 mm away in free space. Its 6 mm window gives 15 μm spacing at 400 output samples per side. No relay magnification factor enters this calculation. ConvertNet learns the mapping between camera and simulation grids from pairs with the same topological charge and SLM command.

For Table 1, each frame's mode-20 power is divided by the total over modes 0–40 for the ideal, aberrated and corrected fields. The [normalization check](Supplement/README.md#checking-the-denominator) also sums all 400 angular Fourier bins for the ideal field. The table uses the 41-mode denominator throughout.

## Environment

Use Python 3.10 or 3.11 and a compatible PyTorch / torchvision pair for the target CPU or GPU. Install the remaining dependencies in the same environment.

```bash
python -m pip install -r requirements.txt
python -B Supplement/run.py --help
python -B -m unittest discover -s tests -v
```

The tests run on CPU with ideal fields, small in-memory models and temporary fixtures. The experiments require the inputs described in the [data layout](Supplement/README.md#input-layout).

## Data splits and coefficient units

- ConvertNet has 1,000 calibration pairs. The first 700 train the translator, the next 200 provide validation, and the remaining 100 test translation. Joint adaptation uses the same training and validation IDs.
- ZernikeNet uses 7,000 simulated training images, 2,000 validation images and 1,000 test images.
- The independent camera test has 300 frames per charge. Store the frames for one charge under `Joint/independent_test/` with matching IDs. Keep calibration and test acquisitions disjoint.

The stored coefficient vector contains 15 entries in radians, including a zero piston at index 0. Each of the 14 errors is the RMSE over frames divided by that mode's sampling half-range. ZR is the arithmetic mean over the 14 normalized errors. For the original paired result, the mean per-mode RMSE before normalization was 0.517 rad. This coefficient statistic differs from the spatial wavefront RMS over a pupil.

## Original training and paired evaluation

The original scripts use project-relative directories. Use a separate working copy for each charge or data budget. Keep earlier checkpoints and result folders separate from new runs.

1. Generate the simulation set with `python ZernikeNet/get_datasets.py` and generate the paired simulation targets with `python ConvertNet/simulate.py` from the calibration coefficients.
2. Run `python ConvertNet/train.py` and `python ZernikeNet/train.py`. Put the selected `best_u.pth` and `best_z.pth` in `Joint/models/`. The two pretraining scripts now keep validation-best snapshots independent of subsequent parameter and batch-normalization updates. Resume checkpoints store the next epoch's learning rate. These fixes apply to future runs and cannot recover an overwritten historical model.
3. Run `python Joint/train.py` for the paired two-stage schedule. This original entry point selects `cuda:3` when CUDA is available. Check the device setting before launching it. Phase 1 updates ConvertNet for 20 epochs while the frozen regressor updates its batch-normalization statistics. Phase 2 jointly trains both networks for 40 epochs.
4. Use `python Joint/test.py` with the original paired inputs. `ExperimentalDataOnly/`, `SimulatedDataOnly/` and `WithoutPretraining/` contain the original baselines. Table 2 calls the regressor in `ExperimentalDataOnly/` **ZernikeNet from scratch**. It starts from random weights and uses paired simulations only for brightness scaling. Direct fine-tuning in Sec. 3.4.1 starts from the simulation-pretrained regressor.

The original scripts use `TRANSZERN_CHARGE` (10, 20 or 30, default 20) for charge-specific simulations. `TRANSZERN_PAIR_BUDGET` selects a paired budget of 100, 300, 600 or 1,000. Each budget takes nested subsets from the training, validation and translation-test partitions in a 70/20/10 split. The supplementary experiments use charge 20.

## Evaluation and timing

The [OAM example](OAM/README.md) uses random errors. For the signed prediction residuals in Table 1, use the [supplementary workflow](Supplement/README.md#oam-recovery).

Run `python measure_time.py` from `TimeCost/` for synchronized batch-one inference timing. Acquisition and SLM updates are excluded.

## Citation

Q. Wang, X. Cheng, D. Sun, C. Zhang, P. Dai and Z. Gao, “TransZern: single-shot sensorless wavefront correction for vortex beams via domain translation,” submitted to *Optics Express*.
