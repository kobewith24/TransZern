"""Sample membership for calibration, joint training and the independent camera test."""
import os
from pathlib import Path

from torch.utils.data import Subset


ROOT = Path(__file__).resolve().parents[1]


def sample_id(filename):
    key = Path(filename).stem.rsplit("_", 1)[-1]
    return int(key) if key.isdecimal() else key


def calibration_ids(dataset):
    # Anchor every stage to the same sorted ConvertNet images, even when the
    # larger Joint directory sorts differently (e.g. unpadded numeric names).
    reference = ROOT / "ConvertNet" / "datasets" / "real_intensity"
    files = sorted(p.name for p in reference.glob("*.png")) if reference.is_dir() else dataset.real_files
    ids = [sample_id(f) for f in files[:1000]]
    if len(ids) != 1000 or len(set(ids)) != 1000:
        raise ValueError("Expected 1,000 distinct calibration image IDs.")
    return ids


def calibration_splits(dataset):
    budget = int(os.environ.get("TRANSZERN_PAIR_BUDGET", "1000"))
    if budget not in (100, 300, 600, 1000):
        raise ValueError("Expected a paired-data budget of 100, 300, 600 or 1000.")
    ids = calibration_ids(dataset)
    positions = {sample_id(f): i for i, f in enumerate(dataset.real_files)}
    if len(positions) != len(dataset.real_files):
        raise ValueError("Duplicate experimental image IDs.")
    indices = []
    for key in ids:
        if key not in positions:
            raise ValueError(f"Missing calibration image ID {key}.")
        index = positions[key]
        if sample_id(dataset.sim_files[index]) != key:
            raise ValueError(f"Simulated image ID mismatch for {key}.")
        if hasattr(dataset, "csv_files") and sample_id(dataset.csv_files[index]) != key:
            raise ValueError(f"Coefficient ID mismatch for {key}.")
        indices.append(index)
    return (Subset(dataset, indices[:7 * budget // 10]),
            Subset(dataset, indices[700:700 + 2 * budget // 10]),
            Subset(dataset, indices[900:900 + budget // 10]))


def independent_test(dataset_class, device, data_dir=None):
    if data_dir is None:
        separate = ROOT / "Joint" / "independent_test"
        data_dir = separate if separate.is_dir() else ROOT / "Joint" / "datasets"
    dataset = dataset_class(data_dir=data_dir, device=device)
    if len(dataset) == 300:
        indices = range(300)
    elif len(dataset) in (1300, 2000):
        # The original 2,000-image layout keeps its published test positions.
        indices = range(len(dataset) - 300, len(dataset))
        reserved = set(calibration_ids(dataset))
        if any(sample_id(dataset.real_files[i]) in reserved for i in indices):
            raise ValueError("Independent test IDs overlap the calibration pool. Supply the separate test acquisition.")
    else:
        raise ValueError("Supply the 300 independent captures or a combined 1,300/2,000-sample directory.")
    keys = [sample_id(dataset.real_files[i]) for i in indices]
    if len(set(keys)) != 300:
        raise ValueError("Expected 300 distinct independent image IDs.")
    for i, key in zip(indices, keys):
        if key != sample_id(dataset.sim_files[i]) or key != sample_id(dataset.csv_files[i]):
            raise ValueError(f"Unmatched images or label for independent sample {key}.")
    return Subset(dataset, indices)
