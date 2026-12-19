"""Shared protocol, reproducibility and atomic file helpers for the add-on."""
import csv
import hashlib
import json
import os
import platform
import pickle
import random
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RANGES = np.repeat([15., 12., 9., 6.], [2, 3, 4, 5])
# Zero-based indices in the 15-element vector (piston is entry 0).
NOLL = np.array([2, 1, 4, 3, 5, 7, 8, 6, 9, 12, 13, 11, 14, 10])


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


@contextmanager
def atomic_path(path):
    """Publish a complete file in a single rename, also for training checkpoints."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix="." + path.stem + "-", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    try:
        yield Path(temp)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def write_json(path, data):
    with atomic_path(path) as temp:
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with atomic_path(path) as temp:
        with temp.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(first))
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)


def bind_config(path, data):
    if path.exists():
        old = read_json(path)
        if old != data:
            keys = sorted(k for k in set(old) | set(data) if old.get(k) != data.get(k))
            raise ValueError(f"{path}: changed {keys}. Use a different --out to keep runs separate.")
    else:
        write_json(path, data)


def seed_torch(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def source_versions():
    paths = sorted(Path(__file__).parent.glob("*.py"))
    paths += [ROOT / name for name in (
        "Joint/model.py", "Joint/utils.py", "ConvertNet/lg_vortex.py",
        "ConvertNet/zernike.py", "OAM/optics.py", "OAM/zernike.py",
        "Joint/experiment_protocol.py",
    )]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths if p.is_file()}


def log_environment(args):
    import torchvision

    info = {
        "python": platform.python_version(), "pytorch": str(torch.__version__),
        "torchvision": str(torchvision.__version__), "numpy": np.__version__,
        "cuda": torch.version.cuda, "device": str(args.device),
        "gpu": torch.cuda.get_device_name(args.device) if args.device.type == "cuda" else None,
        "seed": args.seed, "smoke": args.smoke, "charge": 20, "source_sha256": source_versions(),
        "command": args.command, "tf32": False, "allow_14": args.allow_14, "combined": args.combined,
        "epoch_checkpoint_interval": args.save_every, "device_index": args.device.index,
    }
    bind_config(args.out / "run_info.json", {k: info[k] for k in ("seed", "smoke", "charge", "source_sha256")})
    write_json(args.out / "environment" / (args.command + ".json"), info)


def load_state(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        # The original trainers saved np.mean(...) as best_val/best_loss.
        # Allow only NumPy floating scalars, scoped to this checkpoint load.
        names = ("numpy.core.multiarray.scalar", "numpy._core.multiarray.scalar")
        requested = next((name for name in names if "GLOBAL " + name in str(exc)), None)
        if requested is None:
            raise
        core = np._core if hasattr(np, "_core") else np.core
        scalar = core.multiarray.scalar
        allowed = [scalar, np.dtype, type(np.dtype("float32")), type(np.dtype("float64"))]
        if requested != scalar.__module__ + ".scalar":
            if not hasattr(torch.serialization, "get_unsafe_globals_in_checkpoint"):
                raise ValueError(f"{path}: NumPy version mismatch. Use a plain state_dict "
                                 "or PyTorch 2.6+ for legacy scalar aliases.") from exc
            allowed.append((scalar, requested))
        if not hasattr(torch.serialization, "safe_globals"):
            raise ValueError(f"{path}: use a plain state_dict or PyTorch 2.5+ for NumPy metrics.") from exc
        with torch.serialization.safe_globals(allowed):
            state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"{path}: expected a state_dict or checkpoint dictionary")
    for key in ("model_state", "state_dict", "model_state_dict"):
        if isinstance(state.get(key), dict):
            state = state[key]
            break
    if not state or not all(isinstance(x, torch.Tensor) for x in state.values()):
        raise ValueError(f"{path}: unrecognized parameters; expected a tensor state_dict")
    if all(key.startswith("module.") for key in state):
        state = {k[7:]: v for k, v in state.items()}
    return state


def load_weights(model, path):
    try:
        model.load_state_dict(load_state(path), strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Checkpoint does not match {type(model).__name__}: {path}\n{exc}") from exc
    return model
