"""Exercise model selection without a dataset, a GPU, or any external checkpoint."""

import importlib.util
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]


class TinyModel(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.register_buffer("batches", torch.zeros((), dtype=torch.long))

    def forward(self, x):
        if self.training:
            self.batches.add_(1)
        return x * self.weight


def load_trainer(folder):
    # The training entry points use sibling imports and change the working directory.
    here = ROOT / folder
    old_cwd, old_path = Path.cwd(), sys.path[:]
    local = ["model", "dataset", "experiment_protocol", "lg_vortex", "zernike", "propagation"]
    shadowed = {name: sys.modules.pop(name, None) for name in local}
    try:
        sys.path.insert(0, str(here))
        spec = importlib.util.spec_from_file_location(folder + "_trainer", here / "train.py")
        trainer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(trainer)
        return trainer
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path
        for name, previous in shadowed.items():
            sys.modules.pop(name, None)
            if previous is not None:
                sys.modules[name] = previous


def tiny_loader(*args, **kwargs):
    return [(torch.ones(1), torch.ones(1))]


class CheckpointTest(unittest.TestCase):
    def run_trainer(self, folder):
        tr = load_trainer(folder)
        tr.DataLoader = tiny_loader
        tr.SummaryWriter = MagicMock()
        tr.tqdm = lambda values, **kw: values
        if folder == "ConvertNet":
            tr.ConvertNet = TinyModel
            tr.RealToSimDataset = list
            tr.calibration_splits = lambda data: ([], [], [])
            values = iter((0.8, 0.2, 0.7, 0.6))

            def loss(pred, target):
                if torch.is_grad_enabled():
                    return pred.square().mean()
                return torch.tensor(next(values))

            tr.NormalizedMSELoss = lambda: loss
        else:
            tr.ZernikeNet = TinyModel
            tr.PreGeneratedDataset = lambda **kwargs: []
            values = iter((0.8, 0.2, 0.7, 0.6))

            def run_epoch(net, loader, optimizer, objective, device, train):
                if not train:
                    return np.float64(next(values)), 0.0
                net.train()
                optimizer.zero_grad()
                net(torch.ones(1)).square().mean().backward()
                optimizer.step()
                return 0.0, 0.0

            tr.train_epoch = run_epoch

        with tempfile.TemporaryDirectory() as temp, patch.object(torch.cuda, "is_available", return_value=False):
            best = Path(temp) / "best.pth"
            last = Path(temp) / "resume.pth"
            def run(epochs):
                tr.train_model(num_epochs=epochs, batch_size=1, save_path=best, resume_path=last)
                return torch.load(last, map_location="cpu", weights_only=True)

            ckpt = run(3)
            saved = torch.load(best, map_location="cpu", weights_only=True)
            self.assertAlmostEqual(ckpt["best_loss"], 0.2, places=6)
            self.assertEqual(ckpt["scheduler_state"]["last_epoch"], 3)
            self.assertEqual(saved["batches"].item(), 2)
            self.assertEqual(ckpt["model_state"]["batches"].item(), 3)
            self.assertFalse(torch.equal(saved["weight"], ckpt["model_state"]["weight"]))
            for name, tensor in saved.items():
                self.assertTrue(torch.equal(tensor, ckpt["best_model_state"][name]))

            # Exercise the previous format, stored one step before the next epoch.
            ckpt["scheduler_state"]["last_epoch"] = 2
            ckpt["scheduler_state"]["T_cur"] = 2
            torch.save(ckpt, last)
            resumed = run(4)
            self.assertEqual(resumed["scheduler_state"]["last_epoch"], 4)
            expected_lr = 1e-6 + (3e-4 - 1e-6) * (1 + math.cos(math.pi * 4 / 20)) / 2
            self.assertAlmostEqual(resumed["optimizer_state"]["param_groups"][0]["lr"], expected_lr, places=11)
            self.assertEqual(resumed["model_state"]["batches"].item(), 4)
            self.assertAlmostEqual(resumed["best_loss"], 0.2, places=6)
            saved_again = torch.load(best, map_location="cpu", weights_only=True)
            for name, tensor in saved.items():
                self.assertTrue(torch.equal(tensor, saved_again[name]))
                self.assertTrue(torch.equal(tensor, resumed["best_model_state"][name]))

    def test_convert(self):
        self.run_trainer("ConvertNet")

    def test_zernike(self):
        self.run_trainer("ZernikeNet")


if __name__ == "__main__":
    unittest.main()
