"""Inference, evaluation, and matched comparisons for the first two experiments."""
import numpy as np
import torch

from Joint.model import JointAberrationCorrection, ZernikeNet
from common import bind_config, digest, fingerprint, load_weights, read_json, write_csv, write_json
from data import Frame, image_hash, index_files, paired_means, read_image, scale_images, test_truth
from metrics import paired_bootstrap, read_predictions, score, write_predictions

EXISTING = {
    "full": "Joint/models/final_joint.pth",
    "experimental": "ExperimentalDataOnly/models/final_direct.pth",
    "scratch": "WithoutPretraining/models/final_joint.pth",
    "simulated": "SimulatedDataOnly/models/final_sim_only.pth",
}


def existing_models(args):
    files = {}
    for name, rel in EXISTING.items():
        path = getattr(args, name + "_weights") or args.weights_root / rel
        if args.models is None:
            if name != "full" and not getattr(args, name + "_weights") and not path.is_file():
                print(f"Skipping unavailable optional model: {name} ({path})")
                continue
        elif name not in args.models:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"{name}: {path}. Supply --{name}-weights or select other --models.")
        files[name] = path
    return files


def open_model(path, joint, device):
    model = JointAberrationCorrection() if joint else ZernikeNet()
    return load_weights(model, path).to(device).eval()


@torch.inference_mode()
def predict_frames(model, frames, ref, args):
    """No label access. ref is None, one fixed scalar or one explicit paired mean per frame."""
    result = []
    for start in range(0, len(frames), args.eval_batch):
        group = frames[start:start + args.eval_batch]
        x = torch.stack([f.image for f in group]).to(args.device, dtype=torch.float32) / 255
        mean = ref[start:start + len(group)] if torch.is_tensor(ref) else ref
        output = model(scale_images(x, mean))
        coeff = output[1] if isinstance(output, tuple) else output
        result.append(coeff.cpu().numpy())
    return np.concatenate(result).astype(np.float64)


def predict_only(args):
    """Independent camera-only entry point, even with CSV and simulation directories removed."""
    settings = read_json(args.calibration_json or args.out / "calibration.json")
    mu = float(settings["mu_train"])
    if not 0 < mu <= 1:
        raise ValueError("Invalid mu_train")
    path = args.checkpoint or args.out / "training/full/final.pth"
    folder = args.camera_dir or args.test_dir / "real_intensity"
    files = index_files(folder)
    frames = [Frame(k, read_image(img), img) for k, img in files.items()]
    model = open_model(path, args.architecture == "joint", args.device)
    dst = args.out / "camera_only"
    bind_config(dst / "config.json", {"checkpoint_sha256": digest(path), "mu_train": mu,
                                      "input_hash": fingerprint([(f.key, image_hash(f.image)) for f in frames]),
                                      "architecture": args.architecture, "n": len(files)})
    pred = predict_frames(model, frames, mu, args)
    write_predictions(dst / "camera_only.csv", list(files), pred)
    print(f"Camera-only predictions: {dst / 'camera_only.csv'}")


def evaluate(args, cal, frames, paths, family):
    """Score after inference. Paired brightness is an explicitly separate diagnostic."""
    ids = [x.key for x in frames]
    directory = args.out / family
    is_old = family == "brightness"
    protocols = ["fixed"]
    if is_old:
        protocols = args.protocols or ["fixed", "raw"]
        if args.protocols is None:
            sims = args.test_dir / "sim_intensity"
            if sims.is_dir() and any(p.suffix.lower() == ".png" for p in sims.iterdir()):
                protocols = [*protocols, "paired"]
            else:
                print("No test sim_intensity folder: running fixed and raw only.")
    bind_config(directory / "evaluation.json", {"calibration": cal.signature, "eval_batch": args.eval_batch})
    def checked_model(name, path):
        # Validate architecture before binding the output directory to a checkpoint.
        model = open_model(path, name in ("full", "scratch"), args.device)
        bind_config(directory / name / "model.json",
                    {"checkpoint_sha256": digest(path), "eval_batch": args.eval_batch})
        return model

    # Finish the label-independent passes before loading any paired test brightness.
    results = {}
    independent = [mode for mode in ("fixed", "raw") if mode in protocols]
    if independent:
        for name, path in paths.items():
            model = checked_model(name, path)
            for mode in independent:
                results[name, mode] = predict_frames(model, frames, cal.mu if mode == "fixed" else None, args)
            del model
    if "paired" in protocols:
        ref = paired_means(args, frames)
        for name, path in paths.items():
            model = checked_model(name, path)
            results[name, "paired"] = predict_frames(model, frames, ref, args)
            del model

    truth = test_truth(args, frames, cal)
    for (name, protocol), pred in results.items():
        output = directory / name / protocol if is_old else directory / name
        summary = score(output, ids, truth, pred, name, protocol)
        print(f"{family}/{name}/{protocol}: ZR={summary['zr']:.6f}, "
              f"mean RMSE={summary['mean_rmse_rad']:.6f} rad", flush=True)
    # Allow one model per invocation without losing earlier verified arms.
    summaries = sorted(directory.glob("*/*/summary.json" if is_old else "*/summary.json"))
    write_csv(directory / "comparison.csv", [read_json(p) for p in summaries])
    if not is_old and all((directory / n / "summary.json").exists() for n in ("direct", "full")):
        direct = read_predictions(directory / "direct/predictions.csv", len(ids))
        full = read_predictions(directory / "full/predictions.csv", len(ids))
        interval = paired_bootstrap(direct, full, 2000, args.seed)
        write_json(directory / "paired_bootstrap.json", interval)
        print(f"Direct minus full ZR: {interval['zr_direct_minus_full']:.6f}, "
              f"95% CI [{interval['ci95_low']:.6f}, {interval['ci95_high']:.6f}]")
