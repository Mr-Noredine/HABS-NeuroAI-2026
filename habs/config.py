"""Configuration JSON explicite et stricte, indépendante des anciens HABS_*."""
from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class FeatureConfig:
    eeg: bool = True
    physio: bool = True
    pupil: bool = True
    windows: tuple = ((1.,5.),(5.,9.))
    sampling_hz: int = 128
    max_bad_fraction: float = .5
    spatial: bool = True


@dataclass(frozen=True)
class RuleConfig:
    trees: int = 48
    max_depth: int = 3
    min_support: int = 20
    min_subjects: int = 5
    min_lift: float = 1.15
    min_subject_fraction: float = .55
    rules_per_class: int = 4
    max_candidates_per_class: int = 32
    exception_depth: int = 3
    max_preferences: int = 64


@dataclass(frozen=True)
class EvaluationConfig:
    folds: int = 4
    ridge_alphas: tuple = (8.,32.,128.,512.)
    bootstrap: int = 1000
    permutations: int = 0


@dataclass(frozen=True)
class Config:
    schema_version: int = 3
    target: str = 'emotion'
    source: str = 'PREPROCESSED'
    subset: str = 'all'
    max_participants: int = 0
    max_trials: int = 0
    seed: int = 2026
    workers: int = 4
    budget_seconds: float = 3300.
    features: FeatureConfig = field(default_factory=FeatureConfig)
    rules: RuleConfig = field(default_factory=RuleConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def to_dict(self):
        return json.loads(json.dumps(asdict(self)))

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value,dict): raise ValueError('Configuration : objet JSON requis')
        unknown=set(value)-{f.name for f in fields(cls)}
        if unknown: raise ValueError(f'Configuration : clés inconnues {sorted(unknown)}')
        value=dict(value)
        for name,kind in [('features',FeatureConfig),('rules',RuleConfig),('evaluation',EvaluationConfig)]:
            sub=value.get(name,{})
            if not isinstance(sub,dict) or set(sub)-{f.name for f in fields(kind)}:
                raise ValueError(f'Configuration {name} invalide')
            value[name]=kind(**sub)
        config=cls(**value)
        config.validate()
        return config

    @classmethod
    def load(cls, path=None):
        path=Path(path) if path else Path(__file__).resolve().parent.parent/'configs/full_clean.json'
        return cls.from_dict(json.loads(path.read_text()))

    def validate(self):
        if self.schema_version!=3 or self.target!='emotion' or self.source not in ('PREPROCESSED','CURATED') or self.subset!='all':
            raise ValueError('v3 : cible emotion, subset all et source documentée requis ; autres tâches via --legacy')
        def integer(value,lo,hi):
            return type(value) is int and lo<=value<=hi
        if not integer(self.workers,1,16) or not integer(self.seed,0,2**32-1) or not integer(self.max_participants,0,10000) or not integer(self.max_trials,0,100000):
            raise ValueError('Limites/seed/workers invalides')
        f,r,e=self.features,self.rules,self.evaluation
        if any(type(getattr(f,k)) is not bool for k in ('eeg','physio','pupil','spatial')) or not f.eeg:
            raise ValueError('EEG requis et options booléennes attendues')
        if not integer(f.sampling_hz,100,512) or not 0<=f.max_bad_fraction<1:
            raise ValueError('Fréquence/qualité invalides')
        if len(f.windows)!=2 or any(len(w)!=2 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in w) or not 0<=w[0]<w[1]<=10 or w[1]-w[0]<2 for w in f.windows):
            raise ValueError('Deux fenêtres de 2 secondes minimum dans [0,10] requises')
        if f.windows[0][1]>f.windows[1][0]: raise ValueError('Fenêtres début/fin chevauchantes')
        if not integer(r.trees,1,256) or not integer(r.max_depth,1,4) or not integer(r.rules_per_class,1,6) or not integer(r.max_candidates_per_class,r.rules_per_class,128):
            raise ValueError('Budget des arbres/règles invalide')
        if not integer(r.min_support,2,100000) or not integer(r.min_subjects,2,10000) or not integer(r.exception_depth,0,3) or not integer(r.max_preferences,0,128):
            raise ValueError('Support/ordre des exceptions invalide')
        if not math.isfinite(r.min_lift) or r.min_lift<1 or not 0<=r.min_subject_fraction<=1:
            raise ValueError('Critères de stabilité invalides')
        if not integer(e.folds,2,10) or not integer(e.bootstrap,0,10000) or not integer(e.permutations,0,1000) or not e.ridge_alphas or any(not math.isfinite(x) or x<=0 for x in e.ridge_alphas):
            raise ValueError('Configuration évaluation invalide')
        if not math.isfinite(self.budget_seconds) or self.budget_seconds<10: raise ValueError('Budget temps invalide')
