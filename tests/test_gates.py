"""Light unit tests for the gate job (no dataset needed)."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

import process
from gates.extract import gsr_to_uS, blink_burst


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
