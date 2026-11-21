# Gate-signal job (heart rate, sweat, blink bursts)

A second job that shares `process.py`, selected by **`job.json`** at the repo root:

```json
{"job": "gates", "workers": 32, "shard": "0/1", "budget_min": 50}
```

- `"job": "gates"` runs `gates/extract.py` on the full dataset (`/data`); anything else (or no file) runs the HABS v3 pipeline as before.
- It **never applies to the one-participant sample**, so `scripts/verify_submission.py` (preflight) still exercises the v3 pipeline unchanged.
- To go back to the v3 GPU run: set `"job": "v3"` (or delete the file) and commit.
- Output (`out_dir`): `gates/<pid>_day<d>.csv` (checkpoint per participant-day), `gates_all.csv.gz`, `gsr_qc.csv`, `gates_summary.json` — a few MB, below the 25 MB download cap.
- Jobs are limited to ~1 h and results of an older job are not guaranteed to be mounted in the next one: use `shard` (`"0/2"` then `"1/2"`) and keep `budget_min` below the limit. Finished participant-days are skipped on a re-run within the same output directory.
- **No eye-tracker data is read** (the organisers reported it is misaligned with the other modalities and the video). Heart rate comes from ECG, sweat from GSR (microsiemens via the SenseBox table; only the clamp at <= -2.14e6 uV is masked), blinks from raw Fp1/Fp2 (CURATED).
- Dependencies: numpy, scipy, pandas only (already in `requirements.txt`).
