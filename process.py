"""Entrée officielle HABS : NOESIS-Trace, IA multimodale traçable (valence et activation).

GPU HABS : process(data_dir, out_dir). Jeu complet → extraction, modèle traçable, règles fiables, explications ;
sample/ (sans notes) → démonstration de lecture des BDF (status DEMO_ONLY).
job.json {"job": "gates"} lance à la place le job du coéquipier (gates/, docs/GATES_JOB.md).

Local : python process.py --data sample --out out/demo
Rejeu d'une table extraite par le GPU : python -m noesis_trace --table rated_features.tsv --out out/trace
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Threads numériques bornés avant NumPy, y compris dans les processus d'extraction.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")


def _job_config(data_dir: Path) -> dict | None:
    """Configuration du job « gates » si job.json le demande, et seulement sur le jeu complet."""
    f = Path(__file__).with_name("job.json")
    if not f.is_file():
        return None
    cfg = json.loads(f.read_text(encoding="utf-8"))
    root = Path(data_dir) / "PREPROCESSED"
    many = root.is_dir() and len(list(root.glob("P*"))) > 1
    return cfg if cfg.get("job") == "gates" and many else None


def process(data_dir: Path, out_dir: Path) -> None:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    cfg = _job_config(data_dir)
    if cfg:
        from gates.extract import run as run_gates
        run_gates(data_dir, out_dir, workers=cfg.get("workers"), shard=cfg.get("shard", "0/1"),
                  budget_min=cfg.get("budget_min", 50))
        return
    from noesis_trace.pipeline import run
    run(data_dir, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="NOESIS-Trace : IA multimodale traçable sur HABS")
    parser.add_argument("--data", type=Path, default=Path("sample"))
    parser.add_argument("--out", type=Path, default=Path("out/trace"))
    a = parser.parse_args()
    process(a.data, a.out)


if __name__ == "__main__":
    main()
