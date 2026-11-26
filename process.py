"""Entrée officielle HABS ; pipeline v3 et accès aux protocoles historiques.

GPU : process(data_dir, out_dir) ; job choisi par job.json (gates, foule, ai = NOESIS-AI v2, sinon v3 configs/full_clean.json).
Local : python process.py --data data --out out/v3 --config configs/full_clean.json
Étape F (foule) : python process.py --foule --data /data --out out/foule
  rejeu d'une table : python process.py --foule --table rated_features.tsv --labels labels_train.csv --out out/f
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
    """Job choisi par job.json à la racine (docs/GATES_JOB.md) : "gates" (job du coéquipier),
    "foule" (étape F, experiments/foule.py), "ai" (NOESIS-AI v2, experiments/noesis_ai_habs.py) ou autre valeur / pas de fichier = pipeline v3.
    Ne s'applique qu'au jeu complet (plus d'un participant), jamais au sample du preflight."""
    import json
    f = Path(__file__).with_name('job.json')
    if not f.is_file(): return None
    cfg = json.loads(f.read_text(encoding='utf-8')); root = Path(data_dir) / 'PREPROCESSED'
    n = len(list(root.glob('P*'))) if root.is_dir() else 0
    return cfg if cfg.get('job') in ('gates', 'foule', 'ai') and n > 1 else None


def _full_dataset(data_dir: Path) -> bool:
    """Jeu complet = labels présents et ≥ 8 participants avec des BDF emotion-video (pas sample/)."""
    if not any((data_dir/name).is_file() for name in ('labels_train.csv','labels.csv')):
        return False
    people={path.parent.name for path in data_dir.glob('PREPROCESSED/P*/*emotion-video*.bdf')}
    return len(people)>=8


def process(data_dir: Path, out_dir: Path) -> None:
    data_dir,out_dir=Path(data_dir),Path(out_dir)
    cfg = _job_config(data_dir)
    if cfg and cfg['job'] == 'gates':
        from gates.extract import run as run_gates
        run_gates(data_dir, out_dir, workers=cfg.get('workers'), shard=cfg.get('shard', '0/1'), budget_min=cfg.get('budget_min', 50))
        return
    if cfg and cfg['job'] == 'foule' and _full_dataset(data_dir):
        # Étape F : la foule physiologique comme argument NOESIS (thèmes vidéo jamais vus).
        from experiments.foule import run as run_foule
        run_foule(data_dir,out_dir)
        return
    if cfg and cfg['job'] == 'ai' and _full_dataset(data_dir):
        # NOESIS-AI v2 : banques de traces, fusion vacuité/dissonance, pannes (experiments/noesis_ai_habs.py).
        from experiments.noesis_ai_habs import run as run_ai
        run_ai(data_dir,out_dir)
        return
    from habs.pipeline import process as run
    run(data_dir,out_dir)


def __getattr__(name):
    """Compatibilité des anciens imports process.nf_*, bp_*, cohort_* et tests."""
    if name.startswith('__'):
        raise AttributeError(name)
    from experiments import legacy
    return getattr(legacy,name)


def main():
    if '--foule' in sys.argv[1:]:
        sys.argv=[arg for arg in sys.argv if arg!='--foule']
        from experiments import foule
        foule.main()
        return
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
