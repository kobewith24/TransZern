"""Estimate OAM from actual signed command residuals, never from random perturbations."""
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ConvertNet.lg_vortex import generate_vortex_beam
from ConvertNet.zernike import generate_phase_map as training_phase
from OAM.optics import angular_spectrum_propagation, generate_lg_vortex
from OAM.zernike import generate_phase_map as historical_phase

from common import bind_config, digest, read_json, write_csv
from metrics import read_predictions

CHARGE = 20
GRID = 400
BAND = np.arange(41)
STATES = ("ideal", "aberrated", "corrected")


class Spectrum:
    """Keep the simulator's ij vortex coordinates paired with (column, row) grid sampling."""

    def __init__(self, device, legacy):
        self.device = device
        self.legacy = legacy
        self.phase = historical_phase if legacy else training_phase
        generate = generate_lg_vortex if legacy else generate_vortex_beam
        self.input = generate(grid_size=GRID, l=CHARGE, L=6e-3, w=2e-3, device=device)
        if not legacy:
            # Factor out exp(i*k*z), a spatially constant phase. Evaluating the
            # remaining small phase in float64 avoids loss of precision at k*z ~ 3.5e6.
            wavelength, distance, pitch = 532e-9, .300, .006 / GRID
            freq = torch.fft.fftfreq(GRID, d=pitch, dtype=torch.float64, device=device)
            q = wavelength ** 2 * (freq[:, None].square() + freq[None, :].square())
            relative_phase = -(2 * math.pi * distance / wavelength) * q / (1 + torch.sqrt(1 - q))
            self.transfer = torch.exp(1j * relative_phase).to(self.input.dtype)
        self.r = torch.linspace(0, GRID // 2 - 1, GRID // 2, device=device)
        if legacy:
            phi = torch.linspace(0, 2 * math.pi, GRID, device=device)
        else:
            phi = torch.arange(GRID, device=device) * (2 * math.pi / GRID)
        radius, angle = torch.meshgrid(self.r, phi, indexing="ij")
        col = radius * torch.sin(angle) + GRID / 2
        row = radius * torch.cos(angle) + GRID / 2
        self.grid = (2 * torch.stack((col, row), dim=-1) / (GRID - 1) - 1).unsqueeze(0)

    def propagate(self, coeff=None):
        incident = self.input
        if coeff is not None:
            phase = self.phase(coeff, grid_size=GRID, device=self.device)
            incident = self.input * torch.exp(1j * phase)
        if self.legacy:
            return angular_spectrum_propagation(incident, wavelength=532e-9, z=.300,
                                                L=.006, device=self.device)
        # Both FFT and transfer function use native (unshifted) frequency order.
        return torch.fft.ifft2(torch.fft.fft2(incident) * self.transfer)

    def power(self, field):
        channels = torch.stack((field.real, field.imag)).unsqueeze(0)
        polar = F.grid_sample(channels, self.grid, mode="bilinear", align_corners=True)[0]
        fourier = torch.fft.fft(torch.complex(polar[0], polar[1]), dim=1) / GRID
        power = (fourier.abs().square() * self.r[:, None]).sum(0)
        return power.cpu().numpy().astype(np.float64)

    def fractions(self, field):
        power = self.power(field)[BAND]
        if not np.isfinite(power).all() or power.sum() <= 0:
            raise ValueError("Invalid power in OAM band 0..40")
        return power / power.sum()

    def check(self, example):
        ideal_field = self.propagate()
        if self.power(ideal_field).argmax() != CHARGE:
            raise ValueError("Ideal vortex peak is not +20. Check FFT and coordinate conventions.")
        ideal = self.fractions(ideal_field)
        exact = self.fractions(self.propagate(example - example))
        if not np.allclose(ideal, exact, atol=2e-6):
            raise ValueError("Zero residual failed to reproduce the ideal spectrum.")
        return ideal


@torch.inference_mode()
def analyze(args, path):
    ids, truth, pred = read_predictions(path, 4 if args.smoke else 300)
    source_hash = digest(path)
    # A numerical-method comparison must use the same signed residuals, even
    # when primary and legacy are run in separate invocations.
    for settings in (args.out / "oam").glob("*/settings.json"):
        if read_json(settings).get("source_sha256") != source_hash:
            raise ValueError("OAM variants in this run use different prediction files. "
                             "Use a new --out for a different set of predictions.")
    truth = torch.as_tensor(truth, device=args.device, dtype=torch.float32)
    pred = torch.as_tensor(pred, device=args.device, dtype=torch.float32)
    for variant in args.variants:
        legacy = variant == "legacy"
        dst = args.out / "oam" / variant
        source = Path(path).resolve()
        label = source.relative_to(args.out).as_posix() if source.is_relative_to(args.out) else source.name
        meta = {"source_sha256": source_hash, "input": label, "n": len(ids),
                "variant": variant, "simulation": "signed measured-command minus predicted coefficients",
                "charge": CHARGE, "grid_size": GRID, "wavelength_nm": 532, "z_mm": 300,
                "L_mm": 6, "w_mm": 2, "aperture_over_L": .45 if legacy else .4,
                "clamp_radius": legacy, "include_angular_endpoint": legacy,
                "transfer_phase": "original_float32" if legacy else "relative_float64",
                "normalization_band": [0, 40], "std_ddof": 0}
        bind_config(dst / "settings.json", meta)
        calc = Spectrum(args.device, legacy)
        ideal = calc.check(truth[0])
        powers = np.empty((len(ids), len(STATES), len(BAND)))
        rows = []
        for i, key in enumerate(ids):
            powers[i, 0] = ideal
            powers[i, 1] = calc.fractions(calc.propagate(truth[i]))
            powers[i, 2] = calc.fractions(calc.propagate(truth[i] - pred[i]))
            for j, state in enumerate(STATES):
                row = {"sample_id": key, "variant": variant, "state": state}
                row.update({f"P{m}": powers[i, j, m] for m in BAND})
                rows.append(row)
            if (i + 1) % 50 == 0:
                print(f"OAM {variant}: {i + 1}/{len(ids)}", flush=True)
        if not np.allclose(powers.sum(axis=2), 1., atol=1e-7):
            raise ValueError("OAM normalization failed")
        means, stds = powers.mean(axis=0), powers.std(axis=0, ddof=0)
        write_csv(dst / "oam.csv", rows)
        write_csv(dst / "mean_spectrum.csv", (
            {"m": m, **{f"{state}_mean": means[j, m] for j, state in enumerate(STATES)},
             **{f"{state}_std": stds[j, m] for j, state in enumerate(STATES)}}
            for m in BAND))
        summary = [{"state": state, "n": len(ids), "mean_P20": means[j, CHARGE],
                    "std_P20": stds[j, CHARGE], "std_ddof": 0} for j, state in enumerate(STATES)]
        write_csv(dst / "oam_summary.csv", summary)
        print(f"OAM {variant}, mean P20: " + ", ".join(
            f"{x['state']}={x['mean_P20']:.6f}" for x in summary))
