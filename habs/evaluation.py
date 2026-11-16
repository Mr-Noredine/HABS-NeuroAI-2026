"""Métriques à douze classes et incertitude regroupée par participant."""
import numpy as np
from .constants import EMOTIONS


def confusion(truth,prediction):
    if len(truth)!=len(prediction): raise ValueError('Tailles des prédictions incompatibles')
    matrix=np.zeros((12,13),int)
    for y,p in zip(truth,prediction):
        matrix[EMOTIONS.index(y),EMOTIONS.index(p) if p in EMOTIONS else 12]+=1
    return matrix


def _from_confusion(matrix):
    total=float(matrix.sum());decisions=float(matrix[:,:12].sum())
    true=np.diag(matrix[:,:12]); actual=matrix.sum(1);predicted=matrix[:,:12].sum(0)
    f1=np.divide(2*true,actual+predicted,out=np.zeros(12,float),where=actual+predicted>0)
    return dict(trials=int(total),correct=int(true.sum()),n_decisions=int(decisions),
                accuracy=float(true.sum()/total) if total else 0.,
                macro_f1=float(f1.mean()),coverage=decisions/total if total else 0.,
                selective_accuracy=float(true.sum()/decisions) if decisions else None,
                per_class={c:dict(support=int(actual[i]),f1=float(f1[i])) for i,c in enumerate(EMOTIONS)},
                confusion=matrix.tolist(),confusion_columns=list(EMOTIONS)+['ABSTAIN'])


def metrics(truth,prediction):
    return _from_confusion(confusion(truth,prediction))


def matched_coverage(rows,symbolic,probabilities):
    predictions=np.array(EMOTIONS)[probabilities.argmax(1)]
    result=np.full(len(rows),'ABSTAIN',object)
    for person in sorted({r['participant'] for r in rows}):
        indices=np.array([i for i,r in enumerate(rows) if r['participant']==person])
        count=sum(symbolic[i]!='ABSTAIN' for i in indices)
        ranking=np.argsort(-probabilities[indices].max(1),kind='stable')[:count]
        result[indices[ranking]]=predictions[indices[ranking]]
    return metrics([r['label'] for r in rows],result.tolist())


def probability_metrics(probability,truth):
    target=np.array([EMOTIONS.index(c) for c in truth]);confidence=probability.max(1)
    correct=probability.argmax(1)==target
    nll=-np.log(np.maximum(probability[np.arange(len(target)),target],np.nextafter(0.,1.))).mean()
    ece=0.
    for lo in np.arange(0,1,.1):
        mask=(confidence>=lo)&((confidence<lo+.1) if lo<.9 else (confidence<=1))
        if mask.any(): ece+=mask.mean()*abs(float(correct[mask].mean()-confidence[mask].mean()))
    return dict(nll=float(nll),brier=float(np.mean(np.sum((probability-np.eye(12)[target])**2,1))),
                ece_10_bins=float(ece),mean_confidence=float(confidence.mean()))


def bootstrap_differences(records,replicates=1000,seed=2026):
    if not replicates: return {'replicates':0}
    people=sorted({r['participant'] for r in records});methods=['symbolic','ridge_multi','ridge_eeg']
    matrices={m:np.array([confusion([r['label'] for r in records if r['participant']==p],
                                   [r[m] for r in records if r['participant']==p]) for p in people]) for m in methods}
    rng=np.random.default_rng(seed);deltas={m:[] for m in methods[1:]}
    for _ in range(replicates):
        indices=rng.integers(len(people),size=len(people))
        scores={m:_from_confusion(v[indices].sum(0))['macro_f1'] for m,v in matrices.items()}
        for m in deltas: deltas[m].append(scores['symbolic']-scores[m])
    return dict(replicates=replicates,unit='participant_id',
                differences={m:dict(mean=float(np.mean(v)),ci95=np.quantile(v,[.025,.975]).tolist()) for m,v in deltas.items()})
