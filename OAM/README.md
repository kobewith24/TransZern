# OAM simulation example

For the **prediction-based OAM estimate** in Sec. 3.3 and Table 1, follow the [supplementary workflow](../Supplement/README.md#oam-recovery). From the repository root, after obtaining the matched TransZern predictions, run

```bash
python -B Supplement/run.py oam
```

Both methods use the same measured-frame predictions. The legacy setting changes numerical parameters, including the soft aperture and angular sampling. Table 1 uses the mode-20 power fraction within modes 0–40. For the ideal-field check with all 400 angular Fourier bins, see [Checking the denominator](../Supplement/README.md#checking-the-denominator).

## Standalone random-residual example

`run_oam_analysis.py` is an independent numerical example. It constructs illustrative predictions by perturbing the commanded coefficients. It does not evaluate a trained model or reproduce the reported prediction-based results.

## Files

- `zernike.py` — Zernike polynomial generation with signed coefficient ranges.
- `optics.py` — Gaussian input beam with helical-phase modulation and angular-spectrum propagation.
- `oam_spectrum.py` — OAM spiral-spectrum computation and numerical summaries.
- `run_oam_analysis.py` — Command-line entry point.
- `results/` — Statistics of the target-mode power fraction.

## Usage

```bash
cd OAM
python run_oam_analysis.py --l 20 --samples 20 --device cuda
```

Options:
- `--l`: topological charge (default 20)
- `--samples`: number of random aberration realizations (default 20)
- `--device`: `cpu` or `cuda` (default `cpu`)
- `--grid-size`: simulation grid size (default 400)

## Output

- `results/oam_summary.txt` — Mean, standard deviation, minimum and maximum of the target fraction in each state.

## Method

The legacy function `generate_lg_vortex` applies a helical phase to a Gaussian input with a soft aperture. At the numerical observation plane, the code interpolates the propagated field $U$ onto a polar grid and computes the angular Fourier coefficients in Eq. (13).

$$c_m(r,z) = \frac{1}{2\pi}\int_0^{2\pi} U(r,\phi,z)e^{-i m \phi}\,d\phi$$

The radial integral gives each mode's power. The default half-width of 20 selects 41 modes centered on the target charge $l$.

$$C_m(z) = \int |c_m(r,z)|^2r\,dr,\qquad P_l = \frac{C_l(z)}{\sum_{q=l-20}^{l+20} C_q(z)}$$

The soft-aperture radius parameter is $r_a=0.45L$ here and $0.40L$ in the primary calculation. For $l=20$, the sum covers $m=0,\ldots,40$. The legacy 400-point angular grid includes both $0$ and $2\pi$, which introduces leakage in the discrete spectrum. The ideal field gives a band fraction of approximately 0.9890 under these settings.

The standalone example draws zero-mean Gaussian errors with a standard deviation of 0.052 times each mode's coefficient half-range. For the manuscript results, the supplementary workflow instead uses the signed difference between each recorded command and its prediction.
