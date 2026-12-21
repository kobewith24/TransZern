"""Coefficient metrics in the manuscript's Noll order and per-sample exports."""
import csv
from pathlib import Path

import numpy as np

from common import NOLL, RANGES, write_csv, write_json

TRUE = [f"a{i}" for i in range(15)]
PRED = [f"pred{i}" for i in range(15)]


def validate_vectors(values, name):
    if values.ndim != 2 or values.shape[1] != 15 or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite [N, 15] coefficients in radians.")
    if not np.allclose(values[:, 0], 0, atol=1e-6):
        raise ValueError(f"{name}: index 0 must be the zero piston.")


def write_predictions(path, ids, pred, truth=None):
    validate_vectors(pred, "Predictions")
    if len(ids) != len(pred) or len(set(ids)) != len(ids):
        raise ValueError("Missing or repeated sample IDs")
    if truth is not None:
        validate_vectors(truth, "Truth")
        if truth.shape != pred.shape:
            raise ValueError("Prediction/label length mismatch")
    rows = []
    for i, key in enumerate(ids):
        row = {"sample_id": key}
        if truth is not None:
            row.update(zip(TRUE, truth[i]))
        row.update(zip(PRED, pred[i]))
        rows.append(row)
    write_csv(path, rows)


def read_predictions(path, expected):
    """Accept the supplement CSV or original tab-separated True/Pred pairs."""
    samples = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        header = fh.readline()
        fh.seek(0)
        reader = csv.DictReader(fh, delimiter="\t" if "\t" in header else ",")
        legacy = "Sample" in (reader.fieldnames or [])
        zkeys = [f"Z{i}" for i in range(15)]
        required = ["Sample", "Type", *zkeys] if legacy else ["sample_id", *TRUE, *PRED]
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: use predictions.csv with true and predicted values or coeffs_joint.txt")
        for row in reader:
            key = row["Sample" if legacy else "sample_id"].strip()
            if not key or None in row:
                raise ValueError(f"Bad sample ID or extra columns on line {reader.line_num} of {path}")
            if legacy:
                kind = row["Type"].strip().lower()
                pair = samples.setdefault(key, {})
                if kind not in ("true", "pred") or kind in pair:
                    raise ValueError(f"Invalid or duplicate {kind} for {key}")
                pair[kind] = [float(row[n]) for n in zkeys]
            else:
                if key in samples:
                    raise ValueError(f"Duplicate prediction ID {key}")
                samples[key] = {"true": [float(row[n]) for n in TRUE], "pred": [float(row[n]) for n in PRED]}
    if len(samples) != expected or any(len(pair) != 2 for pair in samples.values()):
        raise ValueError(f"Expected {expected} complete prediction/label pairs in {path}, got {len(samples)} IDs")
    a = np.array([pair["true"] for pair in samples.values()])
    pred = np.array([pair["pred"] for pair in samples.values()])
    validate_vectors(a, "Truth")
    validate_vectors(pred, "Predictions")
    if (np.abs(a[:, 1:]) > RANGES + 1e-4).any():
        raise ValueError("Unexpected label ranges. Check units and internal order.")
    return list(samples), a, pred


def mode_errors(truth, pred):
    a = np.asarray(truth, dtype=np.float64)
    b = np.asarray(pred, dtype=np.float64)
    validate_vectors(a, "Truth")
    validate_vectors(b, "Predictions")
    if a.shape != b.shape or not len(a):
        raise ValueError("Truth and prediction arrays must have the same nonzero row count.")
    before = np.sqrt(np.mean(a[:, 1:] ** 2, axis=0)) / RANGES
    rad = np.sqrt(np.mean((a[:, 1:] - b[:, 1:]) ** 2, axis=0))
    return before, rad / RANGES, rad


def score(directory, ids, truth, pred, model, protocol):
    before, after, rad = mode_errors(truth, pred)
    write_predictions(directory / "predictions.csv", ids, pred, truth)
    rows = []
    for noll, k in enumerate(NOLL, start=2):
        b, e = float(before[k - 1]), float(after[k - 1])
        rows.append({
            "noll": f"Z{noll}", "internal_index": k, "n": len(ids),
            "half_range_rad": RANGES[k - 1], "before": b, "after": e,
            "rmse_rad": rad[k - 1], "improvement_pct": 100 * (1 - e / b) if b else "",
            "sign_reversals": np.count_nonzero(truth[:, k] * pred[:, k] < 0),
            "zero_true": np.count_nonzero(truth[:, k] == 0),
        })
    write_csv(directory / "rmse_per_mode.csv", rows)
    summary = {"model": model, "protocol": protocol, "n": len(ids),
               "baseline_zr": float(before.mean()), "zr": float(after.mean()),
               "mean_rmse_rad": float(rad.mean())}
    write_json(directory / "summary.json", summary)
    return summary


def paired_bootstrap(direct, full, count, seed):
    """Resample the same frames for both models and recompute all 14 roots."""
    ids, a, d_pred = direct
    other_ids, b, f_pred = full
    if ids != other_ids or not np.array_equal(a, b):
        raise ValueError("Paired comparison requires identical ordered test IDs and labels.")
    d_sq = ((a[:, 1:] - d_pred[:, 1:]) / RANGES) ** 2
    f_sq = ((b[:, 1:] - f_pred[:, 1:]) / RANGES) ** 2
    rng = np.random.default_rng(seed)
    deltas = np.empty(count)
    for start in range(0, count, 100):
        indices = rng.integers(0, len(ids), size=(min(100, count - start), len(ids)))
        d = np.sqrt(d_sq[indices].mean(axis=1)).mean(axis=1)
        f = np.sqrt(f_sq[indices].mean(axis=1)).mean(axis=1)
        deltas[start:start + len(indices)] = d - f
    return {"n": len(ids), "resamples": count, "seed": seed,
            "zr_direct_minus_full": float(np.mean(np.sqrt(d_sq.mean(0)) - np.sqrt(f_sq.mean(0)))),
            "ci95_low": float(np.quantile(deltas, .025)), "ci95_high": float(np.quantile(deltas, .975))}
