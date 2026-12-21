"""Pair by acquisition identifier, split before calibration, and read camera images raw."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

from common import RANGES, bind_config, fingerprint, write_csv, write_json

try:
    from Joint.experiment_protocol import sample_id
except ModuleNotFoundError as exc:
    if exc.name != "Joint.experiment_protocol":
        raise

    # Older server checkouts may predate the shared splitting helper.
    def sample_id(filename):
        value = Path(filename).stem.rsplit("_", 1)[-1]
        return int(value) if value.isdecimal() else value


def index_files(folder, suffix=".png"):
    """Keep the original lexicographic order but join other modalities by ID."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing directory: {folder}")
    files = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() != suffix:
            continue
        key = str(sample_id(path.name))
        if not key or key in files:
            raise ValueError(f"Empty/duplicate ID '{key}' in {folder}: {path.name}")
        files[key] = path
    if not files:
        raise ValueError(f"No {suffix} files in {folder}")
    return files


def required(files, key, purpose):
    if key not in files:
        raise ValueError(f"Missing {purpose} for sample ID {key}")
    return files[key]


def read_image(path):
    content = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(content, cv2.IMREAD_UNCHANGED) if content.size else None
    if img is None or img.dtype != np.uint8 or img.shape[:2] != (400, 400):
        raise ValueError(f"Expected a readable 400x400 8-bit camera or simulated PNG: {path}")
    if img.ndim == 3:
        # Match the original loader's OpenCV grayscale decoding for RGB exports.
        img = cv2.imdecode(content, cv2.IMREAD_GRAYSCALE)
    return torch.from_numpy(img).unsqueeze(0)


def read_coeff(path, allow14):
    values = np.loadtxt(path, delimiter=",", dtype=np.float64, encoding="utf-8-sig").reshape(-1)
    if allow14 and values.size == 14:
        values = np.r_[0., values]
    if values.size != 15 or not np.isfinite(values).all() or abs(values[0]) > 1e-6:
        raise ValueError(f"Expected 15 finite coefficients starting with zero piston: {path}. "
                         "Use --allow-14 only for files with the piston omitted.")
    if np.any(np.abs(values[1:]) > RANGES + 1e-4):
        raise ValueError(f"Coefficient outside the l=20 protocol range: {path}. Check units/order.")
    return values


def image_hash(img):
    return hashlib.sha256(img.numpy().tobytes()).hexdigest()


def label_hash(a):
    rounded = np.round(a, 6).astype("<f8")
    rounded[rounded == 0] = 0  # Canonicalize negative zero before hashing.
    return hashlib.sha256(rounded.tobytes()).hexdigest()


def scale_images(x, ref):
    """x is Bx1xHxW in [0,1]. ref is a training scalar or a mean for each item."""
    if ref is None:
        return x
    mean = x.mean(dim=(-2, -1), keepdim=True)
    factor = torch.as_tensor(ref, device=x.device, dtype=x.dtype).reshape(-1, 1, 1, 1)
    scaled = x * (factor / mean.clamp_min(1e-6))
    return torch.where(mean > 1e-6, scaled.clamp(0, 1), x)


@dataclass
class Frame:
    key: str
    image: torch.Tensor
    path: Path
    target: torch.Tensor = None
    coeff: np.ndarray = None


@dataclass
class Calibration:
    train: list
    val: list
    ids: set
    image_hashes: set
    label_hashes: set
    mu: float
    signature: str


def calibration(args, require_labels=True):
    """Calculate brightness exclusively from training targets. Never use test data."""
    base = args.calibration_dir
    anchor = args.anchor_dir
    if anchor is None:
        candidate = args.data_root / "ConvertNet" / "datasets"
        anchor = candidate if not args.custom_calibration and (candidate / "real_intensity").is_dir() else base
    real = index_files(base / "real_intensity")
    simulated = index_files(base / "sim_intensity")
    labels = index_files(base / "csv", ".csv") if (base / "csv").is_dir() else {}
    anchor_files = index_files(anchor / "real_intensity")
    n = len(anchor_files)
    if n not in (1000, 1300, 2000) and not (args.smoke and n >= 14):
        raise ValueError(f"Expected 1,000 calibration images or a combined directory, got {n} in {anchor}")
    if n > 1000 and not args.combined:
        raise ValueError("Confirm combined data with --combined or supply a 1,000-frame --anchor-dir.")
    anchor_ids = list(anchor_files)
    cuts = [("train", 0, 700), ("val", 700, 900), ("heldout", 900, 1000)]
    if args.smoke:
        cuts = [("train", 0, 8), ("val", 700, 704), ("heldout", 900, 902)] if n >= 1000 else [
            ("train", 0, 8), ("val", 8, 12), ("heldout", 12, 14)]
    groups = {"train": [], "val": []}
    manifest, values, used_images, used_labels = [], [], {}, {}
    means = []
    for split, start, stop in cuts:
        for key in anchor_ids[start:stop]:
            camera_path = required(real, key, "calibration image")
            sim_path = required(simulated, key, "calibration simulation")
            img, target = read_image(camera_path), read_image(sim_path)
            ih = image_hash(img)
            if anchor != base and image_hash(read_image(anchor_files[key])) != ih:
                raise ValueError(f"Different camera data for ID {key} in {base} and {anchor}.")
            if ih in used_images:
                raise ValueError(f"Duplicate camera image: {used_images[ih]} and {camera_path}")
            used_images[ih] = camera_path
            if require_labels and split != "heldout":
                required(labels, key, "training/validation label")
            coeff = read_coeff(labels[key], args.allow_14) if key in labels else None
            ah = label_hash(coeff) if coeff is not None else ""
            if ah and ah in used_labels:
                raise ValueError(f"Repeated coefficient vector: {used_labels[ah]} and {labels[key]}")
            if ah:
                used_labels[ah] = labels[key]
                values.append(coeff)
            if split == "train":
                means.append(float(target.double().mean() / 255))
            if split != "heldout":
                groups[split].append(Frame(key, img, camera_path, target, coeff))
            manifest.append({"split": split, "sample_id": key, "camera": camera_path.name,
                             "simulation": sim_path.name, "camera_sha256": ih,
                             "simulation_sha256": image_hash(target), "label_sha256": ah})
    mu = float(np.mean(means))
    if not 0 < mu <= 1:
        raise ValueError(f"Invalid training mean {mu}. Check the simulated training images.")
    signature = fingerprint(manifest)
    info = {"train": len(groups["train"]), "validation": len(groups["val"]),
            "heldout": len(manifest) - len(groups["train"]) - len(groups["val"]),
            "mu_train": mu, "calibration_hash": signature, "labels_checked": len(values)}
    if values:
        info.update(coefficient_stats(np.stack(values)))
    bind_config(args.out / "calibration.json", info)
    write_csv(args.out / "calibration_manifest.csv", manifest)
    print(f"Calibration {info['train']}/{info['validation']}/{info['heldout']}; mu_train={mu:.10g}")
    return Calibration(groups["train"], groups["val"], set(row["sample_id"] for row in manifest),
                       set(used_images), set(used_labels), mu, signature)


def coefficient_stats(values):
    return {"min_rad": values.min(axis=0).tolist(), "max_rad": values.max(axis=0).tolist(),
            "negative_fraction": np.mean(values < 0, axis=0).tolist()}


def camera_frames(args, cal):
    """Load only camera PNGs. Scoring labels are joined later, after prediction."""
    real = index_files(args.test_dir / "real_intensity")
    keys = list(real)
    if args.combined:
        if len(keys) not in (1300, 2000):
            raise ValueError("--combined expects 1,300 or 2,000 frames; check --test-dir.")
        keys = keys[-300:]
        if set(keys) & cal.ids:
            raise ValueError("Combined test and calibration sample IDs overlap. Use a verified split.")
    if args.smoke:
        keys = keys[:4]
    expected = 4 if args.smoke else 300
    if len(keys) != expected:
        raise ValueError(f"Expected {expected} independent test frames, got {len(keys)}. "
                         "For verified combined data use --combined.")
    rows, frames, seen = [], [], set()
    for key in keys:
        img = read_image(real[key])
        sha = image_hash(img)
        if sha in seen or sha in cal.image_hashes:
            raise ValueError(f"Duplicate test/calibration camera data: {real[key]}")
        seen.add(sha)
        frames.append(Frame(key, img, real[key]))
        rows.append({"sample_id": key, "camera": real[key].name, "camera_sha256": sha})
    overlap = len(set(keys) & cal.ids)
    if overlap:
        print(f"Separate folders reuse {overlap} numeric IDs. Check acquisition records as well.")
    bind_config(args.out / "test_images.json", {"count": len(rows), "test_hash": fingerprint(rows),
                                               "reused_local_ids": overlap})
    write_csv(args.out / "test_manifest.csv", rows)
    return frames


def test_truth(args, frames, cal):
    paths = index_files(args.test_dir / "csv", ".csv")
    values = []
    seen = set()
    for f in frames:
        a = read_coeff(required(paths, f.key, "test label"), args.allow_14)
        key = label_hash(a)
        if key in seen or key in cal.label_hashes:
            raise ValueError(f"Repeated test/calibration command vector for {f.key}. Verify independence.")
        seen.add(key)
        values.append(a)
    arr = np.stack(values)
    info = coefficient_stats(arr)
    info["label_hash"] = fingerprint(arr.tolist())
    bind_config(args.out / "test_labels.json", info)
    return arr


def paired_means(args, frames):
    paths = index_files(args.test_dir / "sim_intensity")
    means = torch.stack([read_image(required(paths, f.key, "paired test target")).float().div(255).mean()
                         for f in frames])
    bind_config(args.out / "paired_means.json", {"fingerprint": fingerprint(means.tolist())})
    return means


def audit_synthetic(args):
    folder = args.data_root / "ZernikeNet" / "datasets" / "csv_simulated"
    if not folder.is_dir():
        print("Synthetic CSV archive unavailable. Check the training log and signed sampling separately.")
        return
    files = index_files(folder, ".csv")
    if len(files) != 10000:
        raise ValueError(f"{folder}: expected 10,000 synthetic coefficient files, got {len(files)}")
    coeffs = np.stack([read_coeff(p, args.allow_14) for p in files.values()])
    stats = {}
    for name, part in [("train", coeffs[:7000]), ("val", coeffs[7000:9000]), ("test", coeffs[9000:])]:
        stats[name] = dict(count=len(part), **coefficient_stats(part))
    write_json(args.out / "synthetic_summary.json", stats)
    if (coeffs[:7000, 1:].min(axis=0) >= 0).any():
        print("WARNING: some pretraining modes have no negative examples. Verify the original sampler.")
