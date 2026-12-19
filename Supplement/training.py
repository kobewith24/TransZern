"""Fixed-reference training. All checkpoints and metrics stay inside this run."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from Joint.model import ConvertNet, JointAberrationCorrection, ZernikeNet
from Joint.utils import zernike_regularizer

from common import (RANGES, atomic_path, bind_config, digest, load_weights,
                    read_json, seed_torch, write_csv, write_json)
from data import scale_images
from metrics import mode_errors

# The supervised coefficient weight is one in every arm.
CASES = {"default": (1., 1e-3), "c_half": (.5, 1e-3), "c_double": (2., 1e-3),
         "r_low": (1., 1e-4), "r_high": (1., 1e-2), "r_zero": (1., 0.)}


def convert_pretraining_loss(output, target):
    # ConvertNet/train.py computes global batch extrema, not per-frame extrema.
    def normalize(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-8)

    return F.mse_loss(normalize(output), normalize(target)) + .3 * (output.mean() - target.mean()).square()


def coefficient_loss(pred, truth, ranges, reg_weight):
    mse = ((pred[:, 1:] - truth[:, 1:]) / ranges).square().mean()
    return mse + reg_weight * zernike_regularizer(pred, pred.device)


def batch(frames, device, mu):
    x = torch.stack([f.image for f in frames]).to(device, dtype=torch.float32) / 255
    target = torch.stack([f.target for f in frames]).to(device, dtype=torch.float32) / 255
    truth = torch.as_tensor(np.stack([f.coeff for f in frames]), device=device, dtype=torch.float32)
    return scale_images(x, mu), target, truth


def epoch(model, kind, frames, mu, config, device, epoch_number, optimizer=None):
    training = optimizer is not None
    model.train(training)
    if training:
        generator = torch.Generator().manual_seed(config["seed"] + epoch_number)
        order = torch.randperm(len(frames), generator=generator).tolist()
    else:
        order = list(range(len(frames)))

    ranges = torch.as_tensor(RANGES, dtype=torch.float32, device=device)
    batch_size = config["batch_size"]
    total, conversion = 0., 0.
    actual, predicted = [], []
    with torch.set_grad_enabled(training):
        for start in range(0, len(frames), batch_size):
            group = [frames[i] for i in order[start:start + batch_size]]
            x, target, truth = batch(group, device, mu)
            if training:
                optimizer.zero_grad(set_to_none=True)

            output, pred = None, None
            if kind == "convert":
                output = model(x)
                loss = convert_pretraining_loss(output, target)
            elif kind == "direct":
                pred = model(x)
                loss = coefficient_loss(pred, truth, ranges, config["reg_w"])
            else:
                # Phase 1 keeps the regressor parameters fixed, but still updates its BN buffers.
                output, pred = model(x)
                loss = config["convert_w"] * F.mse_loss(output, target)
                if kind == "joint":
                    loss = loss + coefficient_loss(pred, truth, ranges, config["reg_w"])

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in {kind} at epoch {epoch_number}")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            elif pred is not None:
                actual.append(truth.cpu().numpy())
                predicted.append(pred.cpu().numpy())
            if output is not None:
                conversion += len(group) * F.mse_loss(output.detach(), target).item()
            total += len(group) * loss.item()

    result = {"loss": total / len(frames)}
    if kind != "direct":
        result["convert_mse"] = conversion / len(frames)
    if predicted:
        _, errors, _ = mode_errors(np.concatenate(actual), np.concatenate(predicted))
        result["zr"] = float(errors.mean())
    return result


def create_model(kind, initial):
    if kind == "convert":
        return ConvertNet()
    if kind == "direct":
        return load_weights(ZernikeNet(), initial["z"])
    model = JointAberrationCorrection()
    if kind == "phase1":
        load_weights(model.convert_net, initial["u"])
        load_weights(model.zernike_net, initial["z"])
        model.set_freeze(convert=False, zernike=True)
    else:
        load_weights(model, initial["phase1"])
    return model


def save_state(path, obj):
    with atomic_path(path) as temp:
        torch.save(obj, temp)


def fit(args, cal, name, kind, initial, epochs, lr, weights=(1., .001)):
    """Resume only an exactly matching stage. Commit the completion marker last."""
    directory = args.out / "training" / name
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / "final.pth"
    last = directory / "resume.pt"
    done = directory / "completed.json"
    best = directory / "best.pth"
    config = {
        "stage": kind, "initial_sha256": {k: digest(v) for k, v in initial.items()},
        "calibration": cal.signature, "mu_train": cal.mu, "seed": args.seed,
        "epochs": epochs, "lr": lr, "weight_decay": 1e-5,
        "batch_size": args.pretrain_batch if kind == "convert" else args.batch_size,
        "convert_w": weights[0], "reg_w": weights[1],
    }
    config_file = directory / "config.json"
    if (done.exists() or last.exists()) and not config_file.is_file():
        raise ValueError(f"Missing stage configuration in {directory}. Cannot verify prior training.")
    if config_file.exists():
        bind_config(config_file, config)
    selected = best if kind == "convert" else final
    if done.exists():
        report = read_json(done)
        if report["sha256"] != digest(selected):
            raise ValueError(f"Changed checkpoint: {selected}")
        print(f"Reusing verified stage: {name}")
        return selected, report

    seed_torch(args.seed)
    model = create_model(kind, initial).to(args.device)
    if not config_file.exists():
        write_json(config_file, config)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=lr, weight_decay=config["weight_decay"])
    if kind == "convert":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=20, T_mult=2, eta_min=1e-6)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    history = []
    best_loss = math.inf
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError(f"Resume configuration mismatch in {directory}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
        best_loss = state["best_loss"]
        del state
        print(f"Resuming {name} after epoch {len(history)}")

    for number in range(len(history) + 1, epochs + 1):
        lr_now = optimizer.param_groups[0]["lr"]
        train = epoch(model, kind, cal.train, cal.mu, config, args.device, number, optimizer)
        val = epoch(model, kind, cal.val, cal.mu, config, args.device, number)
        row = {"epoch": number, "lr": lr_now, "train_loss": train["loss"],
               **{"val_" + k: v for k, v in val.items()}}
        history.append(row)
        print(f"{name} {number}/{epochs} train={train['loss']:.6g} val={val['loss']:.6g}"
              + (f" ZR={val['zr']:.6f}" if "zr" in val else ""), flush=True)
        if kind == "convert" and val["loss"] < best_loss:
            best_loss = val["loss"]
            save_state(best, model.state_dict())
        scheduler.step()
        write_csv(directory / "history.csv", history)
        if number % args.save_every == 0 and number < epochs:
            save_state(last, {"config": config, "model": model.state_dict(),
                              "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                              "history": history, "best_loss": best_loss})

    if kind != "convert":
        save_state(final, model.state_dict())
    report = {"name": name, "sha256": digest(selected), "last": history[-1]}
    if kind == "convert":
        report["best"] = min(history, key=lambda row: row["val_loss"])
    write_json(done, report)
    last.unlink(missing_ok=True)
    return selected, report


def initial_z(args):
    if args.best_z:
        path = args.best_z
    else:
        path = args.weights_root / "Joint/models/best_z.pth"
        if not path.is_file():
            path = args.weights_root / "ZernikeNet/models/best_z.pth"
    if not path.is_file():
        raise FileNotFoundError("Provide the original simulation-pretrained regressor via --best-z.")
    return path


def verify_external_stage(path, stage, cal):
    """Check the provenance of a supplied Supplement checkpoint when recorded."""
    cfg = path.parent / "config.json"
    end = path.parent / "completed.json"
    info = read_json(cfg) if cfg.is_file() else {}
    if "stage" not in info or "calibration" not in info:
        print(f"WARNING: no Supplement metadata for {path}. Verify the {stage} stage "
              "and training-only calibration from the original logs.", flush=True)
        return
    if info["stage"] != stage or info["calibration"] != cal.signature or info.get("mu_train") != cal.mu:
        raise ValueError(f"{path}: wrong training stage, calibration split or fixed brightness.")
    if not end.is_file() or read_json(end).get("sha256") != digest(path):
        raise ValueError(f"{path}: not the verified checkpoint of the completed {stage} stage.")


def phase_one(args, cal):
    z = initial_z(args)
    u = args.fixed_u
    if u is None:
        u, _ = fit(args, cal, "convert", "convert", {}, args.pretrain_epochs, 3e-4)
    else:
        verify_external_stage(u, "convert", cal)
    path, _ = fit(args, cal, "phase1", "phase1", {"u": u, "z": z}, args.phase1_epochs, 1e-4)
    return path


def joint_stage(args, cal, phase1, case):
    name = "full" if case == "default" else "sensitivity_" + case
    return fit(args, cal, name, "joint", {"phase1": phase1}, args.epochs, 5e-5, CASES[case])


def train_pair(args, cal):
    z = initial_z(args)
    if not (args.out / "finetune/design.json").exists():
        # An invalid initial regressor must not pin this run to the wrong SHA.
        load_weights(ZernikeNet(), z)
    bind_config(args.out / "finetune/design.json", {
        "z_sha256": digest(z), "calibration": cal.signature,
        "seed": args.seed, "batch_size": args.batch_size, "epochs": args.epochs,
        "lr": 5e-5, "reg_w": .001, "scaling": "fixed",
    })
    models = {}
    if "direct" in args.branches:
        models["direct"], _ = fit(args, cal, "direct", "direct", {"z": z}, args.epochs, 5e-5,
                                  weights=(0., .001))
    if "full" in args.branches:
        phase1 = phase_one(args, cal)
        models["full"], _ = joint_stage(args, cal, phase1, "default")
    return models


def sensitivity(args, cal):
    # A standalone sweep may use a previously exported end-of-epoch-20 model.
    phase1_folder = args.out / "training/phase1"
    if args.phase1_weights:
        phase1 = args.phase1_weights
        verify_external_stage(phase1, "phase1", cal)
        load_weights(JointAberrationCorrection(), phase1)
    elif (phase1_folder / "completed.json").exists():
        # Use the exact saved state even if the initial pretrained weights were archived.
        phase1 = phase1_folder / "final.pth"
        if not (phase1_folder / "config.json").is_file():
            raise ValueError("Missing Phase 1 configuration. Cannot verify its calibration.")
        verify_external_stage(phase1, "phase1", cal)
    else:
        phase1 = phase_one(args, cal)
    start_hash = digest(phase1)
    target = args.out / "sensitivity"
    bind_config(target / "design.json", {"phase1_sha256": start_hash, "calibration": cal.signature,
                                         "epochs": args.epochs, "batch_size": args.batch_size,
                                         "seed": args.seed, "cases": list(args.cases)})
    results = []
    for case in args.cases:
        if digest(phase1) != start_hash:
            raise ValueError("The Phase 1 checkpoint changed during the sweep")
        _, report = joint_stage(args, cal, phase1, case)
        val = report["last"]
        cw, rw = CASES[case]
        results.append({"case": case, "convert_w": cw, "zernike_w": 1., "reg_w": rw,
                        "seed": args.seed, "epoch": val["epoch"], "n_val": len(cal.val),
                        "val_zr": val["val_zr"], "val_convert_mse": val["val_convert_mse"],
                        "phase1_sha256": start_hash})
        write_csv(target / "sensitivity.csv", results)
