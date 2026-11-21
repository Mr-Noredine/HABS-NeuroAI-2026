"""Light unit tests for the gate job (no dataset needed)."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

import process
from gates.extract import gsr_to_uS, blink_burst, rmssd, resp_features, band_powers, eeg_features


class GatesTests(unittest.TestCase):
    def test_gsr_clamp_is_masked_but_large_voltages_are_kept(self):
        us = gsr_to_uS(np.array([-2147483.648, -2.14e6, 14199.0, -1.2e6, 1.5e6]))
        self.assertTrue(np.isnan(us[0]) and np.isnan(us[1]))               # sentinel and the clamp value -> NaN
        self.assertTrue(np.all(np.isfinite(us[2:])))                        # valid readings beyond +-1 V are NOT discarded
        self.assertGreater(us[4], us[2])                                     # more positive voltage = higher conductance
        self.assertAlmostEqual(float(us[2]), 8.0, delta=0.5)

    def test_blink_burst(self):
        self.assertEqual(blink_burst(np.array([1.0, 1.5, 2.2, 8.0]), 0.0), (4, 1))   # 3 blinks within 3 s
        self.assertEqual(blink_burst(np.array([1.0, 5.0, 9.0]), 0.0), (3, 0))
        self.assertEqual(blink_burst(np.array([20.0]), 0.0), (0, 0))

    def test_rmssd(self):
        beats = np.cumsum([0.0] + [0.8, 0.9] * 6)                              # alternating R-R 0.8 / 0.9 s -> successive differences 0.1 s
        self.assertAlmostEqual(rmssd(beats, 0.0), 100.0, delta=1.0)
        self.assertTrue(np.isnan(rmssd(np.array([0.0, 1.0, 2.0]), 0.0)))      # too few beats

    def test_resp_features(self):
        rate, cv = resp_features(np.arange(0.0, 20.0, 4.0), 0.0, 20.0)         # a breath every 4 s
        self.assertAlmostEqual(rate, 15.0, delta=0.01); self.assertAlmostEqual(cv, 0.0, delta=1e-9)
        self.assertTrue(np.isnan(resp_features(np.array([1.0, 9.0]), 0.0, 20.0)[0]))

    def test_band_powers_and_blink_masking(self):
        t = np.arange(1000) / 1000.0; epochs = np.stack([10 * np.sin(2 * np.pi * 10 * t)] * 5)          # 10 Hz = alpha
        p = band_powers(epochs); self.assertEqual(max(p, key=p.get), "alpha")
        x = {c: np.tile(10 * np.sin(2 * np.pi * 10 * t), 12) for c in ("F3", "F4", "Fz", "C3", "C4", "Pz", "P3", "P4", "O1", "O2", "POz")}
        f = eeg_features(x, 0.0, None); self.assertGreater(f["eeg_occipital_alpha"], f["eeg_occipital_beta"]); self.assertAlmostEqual(f["eeg_faa"], 0.0, delta=1e-6)
        self.assertEqual(eeg_features(x, 0.0, np.arange(0.5, 10.5, 1.0)), {})                               # a blink in (almost) every epoch -> too few clean epochs

    def test_job_switch_never_applies_to_the_sample(self):
        with tempfile.TemporaryDirectory() as t:
            one, many = Path(t) / "one", Path(t) / "many"
            (one / "PREPROCESSED" / "P001").mkdir(parents=True)
            for p in ("P001", "P002"): (many / "PREPROCESSED" / p).mkdir(parents=True)
            job = Path(process.__file__).with_name("job.json"); had = job.exists(); old = job.read_text() if had else None
            try:
                job.write_text(json.dumps({"job": "gates"}))
                self.assertIsNone(process._job_config(one))                  # sample-like: default pipeline (preflight unchanged)
                self.assertEqual(process._job_config(many)["job"], "gates")  # full dataset: gates job
                job.write_text(json.dumps({"job": "v3"}))
                self.assertIsNone(process._job_config(many))
            finally:
                job.write_text(old) if had else job.unlink()


if __name__ == "__main__": unittest.main()
