"""Orchestration explicite, étapes atomiques et graphe final reproductible."""
from collections import Counter
from dataclasses import asdict
import importlib.metadata
import json
import platform
import time
from pathlib import Path
import numpy as np
from .artifacts import write_json,file_hash
from .config import Config
from .constants import EMOTIONS
from .data import collect,subject_folds,trial_key,_clean_json
from .evaluation import metrics,matched_coverage,probability_metrics,bootstrap_differences
from .features import FeatureEngine,predictor_fields
from .learning import fit_ridge,predict_ridge,learn_symbolic
from .reasoning import nf_hash,nf_save,PreparedReasoner,nf_load
from .contexts import nf_rule_mask


def _check_budget(deadline,stage):
    if deadline is not None and time.monotonic()>deadline:
        raise TimeoutError(f'Budget épuisé avant {stage} ; étapes terminées conservées')


def _code_identity():
    return {p.name:file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))}


def _partition(rows,fold):
    return [[r for r in rows if r['participant'] in set(fold[k])]
            for k in ('discovery_subjects','validation_subjects','test_subjects')]


def _fit_baseline(discovery,validation,features,alphas):
    if not features: raise ValueError('Aucun prédicteur disponible pour une baseline')
    choices=[]
    for alpha in alphas:
        model=fit_ridge(discovery,features,alpha)
        probability=predict_ridge(model,validation)
        score=metrics([r['label'] for r in validation],np.array(EMOTIONS)[probability.argmax(1)].tolist())
        choices.append((score['macro_f1'],-probability_metrics(probability,[r['label'] for r in validation])['nll'],model))
    best=max(choices,key=lambda x:x[:2])[2]
    # Same discovery subjects as rules; validation only selects alpha/temperature.
    calibrations=[]
    for temperature in (.25,.5,1.,2.,4.):
        candidate=dict(best,temperature=temperature)
        score=probability_metrics(predict_ridge(candidate,validation),[r['label'] for r in validation])['nll']
        calibrations.append((score,temperature))
    best['temperature']=min(calibrations)[1]
    best['selection_subjects']=sorted({r['participant'] for r in validation})
    return best


def _save_learned(root,learned,perception,identity):
    nf_save(root,learned['graph'],learned['catalog'],dict(learned['provenance'],run_identity=identity),perception)
    write_json(root/'candidates.json',learned['candidates'])
    write_json(root/'proposal_catalog.json',learned['proposal_catalog'])
    theory=learned['theory'];catalog=learned['catalog']
    lines=['# Graphe dérivé des données — pas une expertise zero-shot','',
           f"{len(theory['rules'])} règles ; {len(theory['exceptions'])} exceptions ; {len(theory['preferences'])} préférences.",'']
    for rule in theory['rules']:
        conditions=[catalog['predicates'][p] for p in rule['conditions']]
        text=' ET '.join(f"{p['field']} {'>' if p['op']=='gt' else '<='} {p['value']:.6g}" for p in conditions)
        lines.append(f"- `{rule['id']}` : {text} → **{rule['conclusion']}**")
    lines+=['','Exceptions et préférences :','', '```json',json.dumps({k:theory[k] for k in ('exceptions','preferences')},ensure_ascii=False,indent=2),'```']
    (root/'rules.md').write_text('\n'.join(lines))
    # Full graph JSON remains the executable artifact; Mermaid shows arguments.
    graph_lines=['flowchart LR']
    for i,r in enumerate(theory['rules']):
        graph_lines.append(f'  r{i}["{r["id"]}"] --> c{EMOTIONS.index(r["conclusion"])}["{r["conclusion"]}"]')
    (root/'graph.mmd').write_text('\n'.join(graph_lines)+'\n')


def _evaluate_fold(rows,fold,root,config,identity,deadline):
    root.mkdir(parents=True,exist_ok=True)
    manifest=root/'complete.json'
    if manifest.exists():
        saved=json.loads(manifest.read_text())
        if saved['identity']!=identity or saved['partition']!=fold: raise ValueError('Pli : identité incompatible')
        if any(file_hash(root/name)!=sha for name,sha in saved['files'].items()): raise ValueError('Pli : intégrité invalide')
        nf_load(root/'graph')
        return json.loads((root/'predictions.json').read_text())
    _check_budget(deadline,f'pli {fold["fold"]}')
    discovery,validation,test=_partition(rows,fold)
    fields=predictor_fields(discovery)
    # Train-only availability filter; no test feature screening.
    fields=[f for f in fields if any(r.get(f) is not None and np.isfinite(r.get(f,np.nan)) for r in discovery)]
    baselines={}
    for name,features in [('ridge_eeg',[f for f in fields if f.startswith('eeg__')]),('ridge_multi',fields)]:
        baselines[name]=_fit_baseline(discovery,validation,features,config.evaluation.ridge_alphas)
    write_json(root/'partition.json',fold)
    write_json(root/'models.json',baselines)
    learned=learn_symbolic(discovery,validation,fields,config.rules,config.seed+fold['fold'])
    _save_learned(root/'graph',learned,baselines,identity)
    _check_budget(deadline,'prédictions du pli')
    probabilities={m:predict_ridge(model,test) for m,model in baselines.items()}
    prepared=PreparedReasoner(learned['graph'],learned['catalog']);decisions=[]
    for start in range(0,len(test),16):
        _check_budget(deadline,'NOESIS')
        decisions+=prepared.infer_many(test[start:start+16])
    labels=[r['label'] for r in test]
    coverage=np.zeros(len(test),bool)
    for rule in learned['theory']['rules']:
        coverage|=nf_rule_mask(rule,test,learned['catalog'])&np.array([r['label']==rule['conclusion'] for r in test])
    records=[]
    for i,row in enumerate(test):
        record={k:row[k] for k in ('participant','day','marker','video','label')}
        record.update(fold=fold['fold'],symbolic=decisions[i]['decision'],reason=decisions[i]['reason'],
                      true_class_rule_applicable=bool(coverage[i]))
        for m,probability in probabilities.items():
            record[m]=EMOTIONS[int(probability[i].argmax())];record[m+'_probability']=probability[i].tolist()
        records.append(record)
    score={m:metrics(labels,[r[m] for r in records]) for m in ('symbolic','ridge_eeg','ridge_multi')}
    score['ridge_matched_symbolic_coverage']=matched_coverage(test,[r['symbolic'] for r in records],probabilities['ridge_multi'])
    score['true_class_rule_coverage']=float(coverage.mean())
    score['calibration']={m:probability_metrics(p,labels) for m,p in probabilities.items()}
    write_json(root/'metrics.json',score);write_json(root/'predictions.json',records)
    write_json(manifest,dict(identity=identity,partition=fold,files={name:file_hash(root/name) for name in ('models.json','partition.json','metrics.json','predictions.json')}))
    print(f'[v3 pli {fold["fold"]}] {len(test)} essais ; macro-F1 règles={score["symbolic"]["macro_f1"]:.4f}, multi={score["ridge_multi"]["macro_f1"]:.4f}',flush=True)
    return records


def _final_graph(rows,out,config,identity,deadline):
    root=out/'final_graph'
    if (root/'complete.json').exists():
        saved=json.loads((root/'complete.json').read_text())
        if saved['identity']!=identity: raise ValueError('Graphe final : identité incompatible')
        nf_load(root);return
    _check_budget(deadline,'graphe final')
    people=np.random.default_rng(config.seed+10000).permutation(sorted({r['participant'] for r in rows}))
    nv=max(2,len(people)//3);validation_ids=set(people[:nv]);discovery=[r for r in rows if r['participant'] not in validation_ids]
    validation=[r for r in rows if r['participant'] in validation_ids]
    fields=[f for f in predictor_fields(discovery) if any(r.get(f) is not None and np.isfinite(r.get(f,np.nan)) for r in discovery)]
    learned=learn_symbolic(discovery,validation,fields,config.rules,config.seed+10000)
    models={'ridge_multi':_fit_baseline(discovery,validation,fields,config.evaluation.ridge_alphas)}
    _save_learned(root,learned,models,identity)
    write_json(root/'complete.json',dict(identity=identity,purpose='deployment_graph_not_a_test_score',
                                       subjects=len(people),no_held_out_evaluation=True))


def run_table(rows,out_dir,config,*,deadline=None):
    config.validate();out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    if not rows or any(r.get('label') not in EMOTIONS for r in rows): raise ValueError('Essais Emotion12 requis')
    if len({trial_key(r) for r in rows})!=len(rows): raise ValueError('Essais dupliqués')
    identity=nf_hash(dict(config=config.to_dict(),rows=_clean_json(rows),code=_code_identity()))
    manifest=out/'run_identity.json'
    if manifest.exists() and json.loads(manifest.read_text())['identity']!=identity:
        raise ValueError('Répertoire de sortie : identité incompatible ; choisir un autre répertoire')
    write_json(manifest,dict(identity=identity,config=config.to_dict(),code=_code_identity()))
    if (out/'complete.json').exists():
        saved=json.loads((out/'complete.json').read_text())
        if saved['identity']!=identity or file_hash(out/'report.json')!=saved['report_sha256']:
            raise ValueError('Rapport final : identité/intégrité incompatible')
        try:
            if not saved.get('files') or any(file_hash(out/name)!=digest for name,digest in saved['files'].items()):
                raise ValueError('Intégrité des artefacts de reprise invalide')
        except FileNotFoundError as exc:
            raise ValueError('Intégrité des artefacts de reprise : fichier absent') from exc
        return json.loads((out/'report.json').read_text())
    folds=subject_folds(rows,config.evaluation.folds,config.seed)
    write_json(out/'partitions.json',folds);records=[]
    for fold in folds:
        records+=_evaluate_fold(rows,fold,out/f'fold_{fold["fold"]}',config,identity,deadline)
        write_json(out/'progress.json',dict(stage='evaluation',folds_done=fold['fold']+1,folds_total=len(folds)))
    truth=[r['label'] for r in records]
    scores={m:metrics(truth,[r[m] for r in records]) for m in ('symbolic','ridge_eeg','ridge_multi')}
    scores['ridge_matched_symbolic_coverage']=matched_coverage(records,[r['symbolic'] for r in records],np.array([r['ridge_multi_probability'] for r in records]))
    by_subject={person:{m:metrics([r['label'] for r in records if r['participant']==person],
                               [r[m] for r in records if r['participant']==person]) for m in ('symbolic','ridge_eeg','ridge_multi')}
                for person in sorted({r['participant'] for r in records})}
    write_json(out/'subjects.json',by_subject);write_json(out/'predictions.json',records)
    _final_graph(rows,out,config,identity,deadline)
    _check_budget(deadline,'rapport final')
    report=dict(schema_version=3,status='COMPLETE',trials=len(records),subjects=len(by_subject),class_order=list(EMOTIONS),
                criterion='outer_participant_id_12class_macro_f1_abstentions_are_errors',metrics=scores,
                uncertainty=bootstrap_differences(records,config.evaluation.bootstrap,config.seed),
                true_class_rule_coverage=float(np.mean([r['true_class_rule_applicable'] for r in records])),
                reasons=dict(Counter(r['reason'] for r in records)),
                class_counts=dict(Counter(truth)),permutations_requested=config.evaluation.permutations,
                scope='exploratory; IDs are not guaranteed unique biological individuals; shared videos may confound',
                final_graph='final_graph/bundle.json',final_graph_is_not_outer_test_model=True)
    if config.evaluation.permutations:
        report['permutation_test']=_permutations(rows,folds,out,config,identity,scores,deadline)
    write_json(out/'report.json',report)
    artifact_hashes={str(p.relative_to(out)):file_hash(p) for p in sorted(out.rglob('*'))
                     if p.is_file() and p!=out/'complete.json' and not p.name.endswith('.tmp')}
    write_json(out/'complete.json',dict(identity=identity,report_sha256=file_hash(out/'report.json'),files=artifact_hashes))
    return report


def _permutations(rows,folds,out,config,identity,observed,deadline):
    """Null label association in discovery/validation, preserve held-out truth."""
    null=[]
    for replicate in range(config.evaluation.permutations):
        _check_budget(deadline,'permutations')
        rng=np.random.default_rng(config.seed+100000+replicate)
        shuffled=[dict(r) for r in rows]
        for person in sorted({r['participant'] for r in shuffled}):
            indices=[i for i,r in enumerate(shuffled) if r['participant']==person]
            values=rng.permutation([shuffled[i]['label'] for i in indices])
            for i,value in zip(indices,values): shuffled[i]['label']=str(value)
        predictions=[]
        for fold in folds:
            test_ids=set(fold['test_subjects'])
            mixed=[dict(r,label=original['label']) if r['participant'] in test_ids else r for r,original in zip(shuffled,rows)]
            fold_identity=nf_hash(dict(parent=identity,replicate=replicate,fold=fold['fold']))
            predictions+=_evaluate_fold(mixed,fold,out/'permutations'/f'null_{replicate}'/f'fold_{fold["fold"]}',config,fold_identity,deadline)
        truth=[r['label'] for r in predictions]
        null.append({m:metrics(truth,[r[m] for r in predictions])['macro_f1'] for m in observed if m in ('symbolic','ridge_eeg','ridge_multi')})
        write_json(out/'permutations/progress.json',null)
    return dict(replicates=len(null),scheme='within_participant_train_validation_labels_relearned_test_truth_fixed',
                p_values={m:(1+sum(n[m]>=observed[m]['macro_f1'] for n in null))/(len(null)+1) for m in null[0]},null=null)


def demo(data_dir,out_dir,config):
    """Même moteur sur le sample sans essais émotionnels : aucun score inventé."""
    import pyedflib
    from .signals import sensor_layout
    root=Path(out_dir);root.mkdir(parents=True,exist_ok=True);examples=[]
    for path in sorted(Path(data_dir).glob(f'{config.source}/P*/*resting-state*.bdf'))[:1]:
        with pyedflib.EdfReader(str(path)) as reader:
            layout=sensor_layout(path,reader)
            raw=FeatureEngine(config.features).from_reader(reader,layout,0.,10.)
            examples.append(dict(recording=path.name,features=_clean_json(raw)))
    if not examples: raise ValueError('Sample sans signal exploitable')
    write_json(root/'sample_features.json',examples)
    write_json(root/'status.json',dict(status='DEMO_ONLY',reason='sample_without_emotion_labels',examples=len(examples)))


def process(data_dir,out_dir,config=None):
    config=config or Config.load();config.validate();out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();deadline=started+config.budget_seconds
    write_json(out/'config.json',config.to_dict())
    versions={p:importlib.metadata.version(p) for p in ('numpy','scipy','pandas','pyedflib','scikit-learn')}
    write_json(out/'environment.json',dict(python=platform.python_version(),packages=versions))
    if not list(Path(data_dir).glob(f'{config.source}/P*/*emotion-video*.bdf')):
        if Path(data_dir).name=='sample': return demo(data_dir,out,config)
        raise ValueError('Dataset complet : fichiers emotion-video absents')
    try:
        write_json(out/'status.json',dict(status='RUNNING',stage='extraction'))
        rows,audit=collect(data_dir,out/'extraction',config,deadline)
        write_json(out/'status.json',dict(status='RUNNING',stage='evaluation',trials=len(rows),subjects=audit['subjects']))
        report=run_table(rows,out/'evaluation',config,deadline=deadline)
        write_json(out/'status.json',dict(status='COMPLETE',seconds=time.monotonic()-started,report='evaluation/report.json',trials=report['trials'],subjects=report['subjects']))
    except Exception as exc:
        write_json(out/'status.json',dict(status='INCOMPLETE',error=type(exc).__name__,message=str(exc),seconds=time.monotonic()-started))
        raise
