"""Regression checks for the Section 3.3 denominator and the optional run audit."""
import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from Supplement import check_oam_band as check


class NormalizationTests(unittest.TestCase):
    def test_band_limits_and_per_frame_normalization(self):
        first = np.zeros(400)
        # The outer bins include order +41 and a negative FFT order.
        first[[0, 20, 40, 41, -1]] = [1, 2, 1, 2, 2]
        second = np.zeros(400)
        second[20] = 3
        rows = [check.fractions(p) for p in (first, second)]
        np.testing.assert_allclose(rows, [[.5, .5, .25], [1., 1., 1.]])
        result = check.summarize("test", "test", rows)
        self.assertEqual(result["coverage_min"], .5)
        self.assertEqual(result["coverage_mean"], .75)
        self.assertEqual(result["P20_band_mean"], .75)
        self.assertEqual(result["P20_all_mean"], .625)
        self.assertEqual(result["P20_all_sd"], .375)
        self.assertEqual(result["mean_difference"], .125)

    def test_invalid_power(self):
        for p in [np.ones(41), np.zeros(400), -np.ones(400), np.full(400, np.nan)]:
            with self.subTest(size=p.size), self.assertRaises(ValueError):
                check.fractions(p)

    def test_ideal_fields_match_manuscript_precision(self):
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(min(4, previous))
        rows = check.compare()
        self.assertEqual([r["method"] for r in rows], ["primary", "legacy"])
        for row, expected in zip(rows, [(.9947, .9986, .9933), (.9916, .9890, .9807)]):
            self.assertEqual((row["field"], row["n"]), ("ideal", 1))
            got = [row[k] for k in ("coverage_mean", "P20_band_mean", "P20_all_mean")]
            np.testing.assert_allclose(got, expected, rtol=0, atol=6e-5)
            self.assertAlmostEqual(got[0] * got[1], got[2], places=12)

    def test_run_uses_signed_residuals_and_checks_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "finetune/full/predictions.csv"
            path.parent.mkdir(parents=True)
            with path.open("w", newline="", encoding="utf8") as f:
                writer = csv.writer(f)
                writer.writerow(["sample_id", *[f"a{i}" for i in range(15)],
                                 *[f"pred{i}" for i in range(15)]])
                for i in range(300):
                    writer.writerow([f"fixture-{i}", 0, 1, *([0] * 13), 0, 3, *([0] * 13)])
            cfg = root / "oam/legacy/settings.json"
            cfg.parent.mkdir(parents=True)
            cfg.write_text(json.dumps({"source_sha256": "wrong"}), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "different prediction"):
                check.fixed_predictions(root, "cpu")
            cfg.write_text(json.dumps({"source_sha256": check.digest(path)}), encoding="utf8")
            fields = check.fixed_predictions(root, "cpu")
            self.assertEqual(fields["corrected"].shape, (300, 15))
            self.assertTrue(torch.all(fields["aberrated"][:, 1] == 1))
            self.assertTrue(torch.all(fields["corrected"][:, 1] == -2))
            self.assertEqual(set(root.rglob("*.csv")), {path})

    def test_default_command_needs_no_experimental_data(self):
        output = io.StringIO()
        with patch.object(check, "fixed_predictions", side_effect=AssertionError), \
                patch("sys.argv", ["check_oam_band.py"]), contextlib.redirect_stdout(output):
            previous = torch.get_num_threads()
            self.addCleanup(torch.set_num_threads, previous)
            check.main()
        rows = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual([r["field"] for r in rows], ["ideal", "ideal"])
        self.assertNotIn("sample_id", rows[0])


if __name__ == "__main__":
    unittest.main()
