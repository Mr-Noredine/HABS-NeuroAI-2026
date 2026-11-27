"""Entrée officielle HABS : NOESIS-Trace, IA multimodale traçable (valence et activation).

GPU HABS : process(data_dir, out_dir). Jeu complet → notre extraction et celle des signaux gates de Youssef El Otmani
(gates/), modèle traçable, règles fiables, explications ; sample/ (sans notes) → démonstration de lecture des BDF.

Local : python process.py --data sample --out out/demo
Rejeu d'une table extraite par le GPU :
    python -m noesis_trace --table rated_features.tsv --gates gates_all.csv.gz --out out/trace
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

# Threads numériques bornés avant NumPy, y compris dans les processus d'extraction.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")


def process(data_dir: Path, out_dir: Path) -> None:
    from noesis_trace.pipeline import full_dataset, run
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    run(data_dir, out_dir)
    if full_dataset(data_dir):                    # étape exploratoire corps seul, après les sorties officielles
        from noesis_trace.corps import run as corps
        corps(data_dir, out_dir / "corps", out_dir / "rated_features.tsv", out_dir / "gates_all.csv.gz")


def main() -> None:
    parser = argparse.ArgumentParser(description="NOESIS-Trace : IA multimodale traçable sur HABS")
    parser.add_argument("--data", type=Path, default=Path("sample"))
    parser.add_argument("--out", type=Path, default=Path("out/trace"))
    a = parser.parse_args()
    process(a.data, a.out)


if __name__ == "__main__":
    main()
