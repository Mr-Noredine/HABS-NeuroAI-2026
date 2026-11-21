"""Entrée officielle HABS ; pipeline v3 et accès aux protocoles historiques.

GPU : process(data_dir, out_dir), profil embarqué configs/full_clean.json.
Local : python process.py --data data --out out/v3 --config configs/full_clean.json
Historique : python process.py --legacy --data data --out out/h4
Les anciens flags (cohort304, backprop-graph, resolve-conflicts…) restent valides.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys

# Bound numerical threads before importing NumPy, including in worker processes.
for _variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_variable,'1')


def _job_config(data_dir):
    """Alternative job selected by job.json at the repo root (see docs/GATES_JOB.md).  It applies ONLY to the full dataset (more than one participant),
    never to the one-participant sample used by scripts/verify_submission.py, so the default v3 pipeline and its preflight are untouched."""
    import json
    f = Path(__file__).with_name('job.json')
    if not f.is_file(): return None
    cfg = json.loads(f.read_text(encoding='utf-8')); root = Path(data_dir) / 'PREPROCESSED'
    n = len(list(root.glob('P*'))) if root.is_dir() else 0
    return cfg if cfg.get('job') == 'gates' and n > 1 else None


def process(data_dir: Path, out_dir: Path) -> None:
    cfg = _job_config(data_dir)
    if cfg:
        from gates.extract import run as run_gates
        run_gates(Path(data_dir), Path(out_dir), workers=cfg.get('workers'), shard=cfg.get('shard', '0/1'), budget_min=cfg.get('budget_min', 50))
        return
    from habs.pipeline import process as run
    run(Path(data_dir),Path(out_dir))


def __getattr__(name):
    """Compatibilité des anciens imports process.nf_*, bp_*, cohort_* et tests."""
    if name.startswith('__'):
        raise AttributeError(name)
    from experiments import legacy
    return getattr(legacy,name)


def main():
    historical={'--legacy','--self-test','--cohort304','--backprop-graph','--rank-conflicts','--resolve-conflicts'}
    if historical & set(sys.argv[1:]):
        sys.argv=[arg for arg in sys.argv if arg!='--legacy']
        from experiments import legacy
        legacy.main()
        return
    parser=argparse.ArgumentParser(description='HABS v3 : features temporelles, règles et NOESIS')
    parser.add_argument('--data',type=Path,default=Path('sample'))
    parser.add_argument('--out',type=Path,default=Path('out/v3'))
    parser.add_argument('--config',type=Path)
    parser.add_argument('--validate-config',action='store_true')
    arguments=parser.parse_args()
    from habs.config import Config
    config=Config.load(arguments.config)
    if arguments.validate_config:
        import json
        print(json.dumps(config.to_dict(),indent=2));return
    from habs.pipeline import process as run
    run(arguments.data,arguments.out,config)


if __name__=='__main__': main()
