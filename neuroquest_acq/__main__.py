"""python -m neuroquest_acq --run-dir <sorties d'un job NOESIS> [--quick] [--workers N]"""
import argparse
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from neuroquest_acq.run import SEEDS, run  # noqa: E402

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")     # console Windows : « − », « · »
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--quick", action="store_true", help="2 graines : vérifier que tout tourne")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--budget-min", type=float, default=0, help="arrêt propre après N minutes (0 = aucun)")
    a = parser.parse_args()
    run(a.run_dir, a.out, seeds=2 if a.quick else SEEDS, workers=a.workers, budget_min=a.budget_min or None)
