"""Rejeu local d'une table extraite : python -m noesis_trace --table rated_features.tsv --out out/trace"""
import argparse
from pathlib import Path

from noesis_trace.pipeline import analyse

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--table", type=Path, required=True, help="rated_features.tsv écrit par le job GPU")
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
analyse(a.table, a.out)
