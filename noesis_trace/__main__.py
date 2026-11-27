"""Rejeu local : python -m noesis_trace --table rated_features.tsv [--gates gates_all.csv.gz] --out out/trace"""
import argparse
from pathlib import Path

from noesis_trace.pipeline import analyse

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--table", type=Path, required=True, help="rated_features.tsv écrit par le job GPU")
ap.add_argument("--gates", type=Path, help="gates_all.csv.gz du job gates (signaux de Youssef El Otmani)")
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
analyse(a.table, a.out, a.gates)
