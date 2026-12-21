"""Check the mode-20 normalization in Sec. 3.3 without training or saving any data.

By default, compute only the two ideal fields. Pass --run to compare the
denominators on an existing fixed-calibration run. Print aggregate CSV to stdout.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

from common import digest, read_json
from metrics import read_predictions
from oam import BAND, CHARGE, GRID, Spectrum


def fractions(power):
    """Return band coverage and the two mode fractions for one propagated field."""
    p = np.asarray(power, dtype=np.float64)
    if p.shape != (GRID,) or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError(f"Expected {GRID} finite nonnegative angular powers")
    band, total = p[BAND].sum(), p.sum()
    if band <= 0 or not np.isfinite(total):
        raise ValueError("Cannot normalize the angular powers")
    return band / total, p[CHARGE] / band, p[CHARGE] / total


def summarize(variant, state, rows):
    """Normalize per frame first, so the covariance of coverage and P20 is retained."""
    coverage, band, all_bins = np.asarray(rows, dtype=np.float64).T
    return {
        "method": variant, "field": state, "n": len(rows),
        "coverage_mean": coverage.mean(), "coverage_min": coverage.min(),
        "P20_band_mean": band.mean(), "P20_band_sd": band.std(ddof=0),
        "P20_all_mean": all_bins.mean(), "P20_all_sd": all_bins.std(ddof=0),
        "mean_difference": (band - all_bins).mean(),
    }


def fixed_predictions(run, device):
    path = run / "finetune/full/predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Expected the fixed-calibration predictions at {path}")
    source = digest(path)
    for name in ("primary", "legacy"):
        config = run / "oam" / name / "settings.json"
        if config.is_file() and read_json(config).get("source_sha256") != source:
            raise ValueError(f"{name} OAM settings refer to a different prediction file")
    _, truth, pred = read_predictions(path, 300)
    # Match the dtype and subtraction order of Supplement/oam.py.
    truth = torch.as_tensor(truth, dtype=torch.float32, device=device)
    pred = torch.as_tensor(pred, dtype=torch.float32, device=device)
    return {"aberrated": truth, "corrected": truth - pred}


@torch.inference_mode()
def compare(run=None, device="cpu"):
    inputs = fixed_predictions(run, device) if run is not None else {}
    results = []
    for variant in ("primary", "legacy"):
        calc = Spectrum(device, legacy=variant == "legacy")
        ideal = calc.power(calc.propagate())
        if ideal.argmax() != CHARGE:
            raise ValueError(f"Unexpected ideal-field peak for {variant}")
        # The same ideal field applies to every sample of a given method.
        results.append(summarize(variant, "ideal", [fractions(ideal)]))
        for state, vectors in inputs.items():
            rows = [fractions(calc.power(calc.propagate(v))) for v in vectors]
            results.append(summarize(variant, state, rows))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Run directory containing finetune/full/predictions.csv")
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda:0")
    args = parser.parse_args()
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        results = compare(args.run, args.device)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    for row in results:
        writer.writerow({key: f"{v:.8f}" if isinstance(v, np.floating) else v
                         for key, v in row.items()})


if __name__ == "__main__":
    main()
