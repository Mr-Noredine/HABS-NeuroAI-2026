"""Corps seul dynamique : extraction d'une vraie session de sample/ (tâche d'artefacts, BDF CURATED et PREPROCESSED)."""
import unittest
from pathlib import Path

import numpy as np

from noesis_trace import corps as C

SAMPLE = Path(__file__).resolve().parents[1] / "sample"


@unittest.skipUnless((SAMPLE / "CURATED/P001/P001_day-1_task-artefact_multimodal.bdf").exists(), "sample/ absent")
class CorpsTests(unittest.TestCase):
    def test_artefact_session(self):
        rows, seq, err = C.corps_day((SAMPLE, "P001", "1"), task="artefact", trial_type="artefact")
        self.assertEqual(err, "")
        self.assertEqual(len(rows), 11)
        self.assertEqual(seq.shape, (11, len(C.SEQ_CHANNELS), C.SEQ_STEPS))
        inside = [r for r in rows if np.isfinite(r.get("blink_lat", np.nan)) and r["marker"] != 10002 and r["marker"] != 10004]
        self.assertGreaterEqual(len(inside), 8)                          # 2 consignes de repos sont dans un autre fichier
        self.assertTrue(all(np.isfinite(r["emg_T7_lvl"]) for r in inside))
        hr = seq[:, C.SEQ_CHANNELS.index("hr")]
        self.assertTrue(40 < np.nanmedian(hr) < 140)                     # fréquence cardiaque plausible

    def test_emg_band_rejects_eeg_and_mains(self):
        t = np.arange(20000) / C.FS
        slow = np.sin(2 * np.pi * 10 * t) * 50 + np.sin(2 * np.pi * 100 * t) * 20     # alpha + harmonique secteur
        fast = np.sin(2 * np.pi * 130 * t) * 5                                          # bande EMG
        self.assertLess(np.std(C.emg_filter(slow)[2000:-2000]), 1.0)
        self.assertGreater(np.std(C.emg_filter(fast)[2000:-2000]), 3.0)


if __name__ == "__main__":
    unittest.main()
