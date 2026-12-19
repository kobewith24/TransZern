#!/usr/bin/env python3
"""Run TransZern supplementary experiments from an unmodified project checkout."""
import argparse
import sys
import zipfile
from pathlib import Path

# Import only pure project modules. The old training entry points change cwd on import.
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import torch
from filelock import FileLock, Timeout

from common import ROOT, atomic_path, log_environment, read_json, seed_torch
from data import audit_synthetic, calibration, camera_frames, test_truth
from evaluation import EXISTING, evaluate, existing_models, predict_only
from oam import analyze
from training import CASES, initial_z, sensitivity, train_pair


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def parse():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("command", choices=["prepare", "brightness", "finetune", "oam",
                                            "sensitivity", "all", "predict", "pack"])
    parser.add_argument("--out", type=Path, help="Base output directory. Smoke runs go in its smoke/ subdirectory.")
    parser.add_argument("--data-root", type=Path, default=ROOT, help="Root with Joint/ and ConvertNet/ datasets")
    parser.add_argument("--weights-root", type=Path, default=ROOT, help="Root with original model folders")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--smoke", action="store_true", help="8/4/2 calibration, 4 test frames, 1 epoch per stage")
    parser.add_argument("--cpu-threads", type=positive, default=4)

    data = parser.add_argument_group("data")
    data.add_argument("--calibration-dir", type=Path, help="Directory containing calibration images, simulations, csv")
    data.add_argument("--anchor-dir", type=Path, help="Root of the original ConvertNet calibration split")
    data.add_argument("--test-dir", type=Path, help="Independent test directory, or verified combined directory")
    data.add_argument("--combined", action="store_true", help="Use last 300 sorted entries of a 1300/2000-image directory")
    data.add_argument("--allow-14", action="store_true", help="14-entry label files omit the zero piston")

    ev = parser.add_argument_group("existing checkpoints and inference")
    ev.add_argument("--models", nargs="+", choices=list(EXISTING), help="Default: full and all available baselines")
    for label, rel in EXISTING.items():
        ev.add_argument("--" + label + "-weights", type=Path, help=f"Override {rel}")
    ev.add_argument("--protocols", nargs="+", choices=["fixed", "raw", "paired"],
                    help="Default: fixed raw, plus paired if test simulations are present")
    ev.add_argument("--eval-batch", type=positive, default=1)
    ev.add_argument("--camera-dir", type=Path, help="predict: folder of raw camera PNGs")
    ev.add_argument("--checkpoint", type=Path, help="predict: checkpoint to run")
    ev.add_argument("--calibration-json", type=Path, help="predict: calibration.json from training")
    ev.add_argument("--architecture", choices=["joint", "zernike"], default="joint")

    train = parser.add_argument_group("fixed-reference training")
    train.add_argument("--best-z", type=Path, help="Simulation-pretrained ZernikeNet weights")
    train.add_argument("--fixed-u", type=Path, help="Optional ConvertNet already pretrained with this fixed calibration")
    train.add_argument("--phase1-weights", type=Path, help="sensitivity only: exact end of fixed Phase 1")
    train.add_argument("--branches", nargs="+", choices=["direct", "full"], default=["direct", "full"])
    train.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    train.add_argument("--batch-size", type=positive, default=4)
    train.add_argument("--pretrain-batch", type=positive, default=8)
    train.add_argument("--pretrain-epochs", type=positive, default=140)
    train.add_argument("--phase1-epochs", type=positive, default=20)
    train.add_argument("--epochs", type=positive, default=40, help="Direct fine-tuning and all Phase 2 runs")
    train.add_argument("--save-every", type=positive, default=5, help="Resume checkpoint interval in epochs")
    train.add_argument("--train-only", action="store_true", help="finetune: do not access the test set yet")

    oam = parser.add_argument_group("OAM analysis at l=20")
    oam.add_argument("--predictions", type=Path, help="oam: predictions.csv or original coeffs_joint.txt")
    oam.add_argument("--variants", choices=["primary", "legacy"], nargs="+", default=["primary", "legacy"])
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("Expected --seed in [0, 2**32).")
    if args.command != "finetune" and args.train_only:
        parser.error("--train-only is for finetune")
    if args.command == "all" and set(args.branches) != {"direct", "full"}:
        parser.error("all requires both branches. Select finetune to run a single branch.")
    if args.phase1_weights and args.command != "sensitivity":
        parser.error("--phase1-weights applies only to sensitivity")
    if args.predictions and args.command != "oam":
        parser.error("--predictions applies only to standalone oam")
    if args.command == "predict" and args.combined and not args.camera_dir:
        parser.error("predict reads the entire --camera-dir. Supply a folder of independent images.")
    for selection in (args.models, args.protocols, args.branches, args.cases, args.variants):
        if selection and len(selection) != len(set(selection)):
            parser.error("Duplicate model, protocol, branch, case or OAM variant.")
    if args.smoke:
        args.pretrain_epochs = args.phase1_epochs = args.epochs = 1
        args.batch_size = args.pretrain_batch = args.eval_batch = 1
    args.out = (args.out or HERE / "runs" / f"l20_seed{args.seed}").resolve()
    if args.smoke:
        args.out = args.out / "smoke"
    args.data_root = args.data_root.resolve()
    args.weights_root = args.weights_root.resolve()
    args.custom_calibration = args.calibration_dir is not None
    joint = args.data_root / "Joint"
    args.calibration_dir = (args.calibration_dir or joint / "datasets").resolve()
    if not args.custom_calibration and not (args.calibration_dir / "real_intensity").is_dir():
        args.calibration_dir = args.data_root / "ConvertNet" / "datasets"
    args.test_dir = (args.test_dir or (args.calibration_dir if args.combined else joint / "independent_test")).resolve()
    if args.anchor_dir:
        args.anchor_dir = args.anchor_dir.resolve()
    if args.device == "auto":
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    args.device = torch.device(args.device)
    if args.device.type not in ("cpu", "cuda"):
        parser.error("--device must be cpu, cuda, or cuda:N")
    if args.device.type == "cuda" and (not torch.cuda.is_available() or (args.device.index or 0) >= torch.cuda.device_count()):
        parser.error("CUDA device unavailable. Use --device cpu or check CUDA_VISIBLE_DEVICES.")
    return args


def pack(args):
    """Whitelist aggregate reports only. No raw images, commands, predictions or weights."""
    patterns = [
        "run_info.json", "calibration.json", "test_images.json", "test_labels.json",
        "synthetic_summary.json", "environment/*.json", "training/*/config.json",
        "training/*/history.csv", "training/*/completed.json",
        "brightness/comparison.csv", "brightness/*/model.json", "brightness/evaluation.json",
        "brightness/*/*/summary.json", "brightness/*/*/rmse_per_mode.csv",
        "finetune/comparison.csv", "finetune/paired_bootstrap.json", "finetune/*/model.json",
        "finetune/design.json", "finetune/evaluation.json",
        "finetune/*/summary.json", "finetune/*/rmse_per_mode.csv",
        "oam/*/settings.json", "oam/*/mean_spectrum.csv", "oam/*/oam_summary.csv",
        "sensitivity/design.json", "sensitivity/sensitivity.csv",
    ]
    paths = sorted(path for pattern in patterns for path in args.out.glob(pattern) if path.is_file())
    if not (args.out / "run_info.json").is_file() or not any(p.suffix == ".csv" for p in paths):
        raise ValueError("No experiment reports to pack in this output directory.")
    if read_json(args.out / "run_info.json")["smoke"] != args.smoke:
        raise ValueError("Check --out and --smoke")
    dest = args.out / ("smoke_summary.zip" if args.smoke else "results_summary.zip")
    with atomic_path(dest) as temp:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in paths:
                if not path.resolve().is_relative_to(args.out):
                    raise ValueError(f"Refusing external output link {path}")
                archive.write(path, path.relative_to(args.out))
    print(f"Aggregate reports: {dest}")


def run(args):
    print(f"{args.command} | {args.device} | {args.out}", flush=True)
    if args.smoke:
        print("SMOKE TEST ONLY: small subset and one epoch. Do not report these results.")
    if args.command == "pack":
        pack(args)
        return

    torch.set_num_threads(args.cpu_threads)
    seed_torch(args.seed)
    log_environment(args)
    if args.command == "predict":
        predict_only(args)
        return
    if args.command == "oam":
        analyze(args, args.predictions or args.out / "finetune/full/predictions.csv")
        return

    if args.command in ("finetune", "all"):
        initial_z(args)
    cal = calibration(args, require_labels=args.command != "brightness")
    if args.command == "sensitivity":
        sensitivity(args, cal)
        return
    if args.train_only:
        train_pair(args, cal)
        return

    frames = camera_frames(args, cal)
    if args.command == "prepare":
        test_truth(args, frames, cal)
        audit_synthetic(args)
        print(f"Checked {len(frames)} test frames, image identities, coefficient ranges and splits.")
        return
    if args.command in ("brightness", "all"):
        evaluate(args, cal, frames, existing_models(args), "brightness")
    if args.command in ("finetune", "all"):
        evaluate(args, cal, frames, train_pair(args, cal), "finetune")
    if args.command == "all":
        analyze(args, args.out / "finetune/full/predictions.csv")
        sensitivity(args, cal)
        pack(args)


def main():
    args = parse()
    if args.command == "pack" and not args.out.is_dir():
        raise FileNotFoundError(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(args.out / ".run.lock"), timeout=0):
            run(args)
    except Timeout as exc:
        raise SystemExit(f"Another run is active in {args.out}. Use a different --out.") from exc


if __name__ == "__main__":
    main()
