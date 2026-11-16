"""Ridge de référence et règles physiques issues d'arbres, sans labels du test."""
from dataclasses import asdict
from collections import Counter
import numpy as np
from .constants import EMOTIONS
from .features import predictor_fields
from .reasoning import nf_hash,nf_compile
from .contexts import nf_masks,nf_rule_mask,nf_evidence,cf_learn_contexts


def feature_matrix(rows,features):
    return np.asarray([[r.get(f,np.nan) for f in features] for r in rows],dtype=float).reshape(len(rows),len(features))


def fit_ridge(rows,features,alpha=128.):
    if not rows or not features: raise ValueError('Ridge : données et features requises')
    x=feature_matrix(rows,features)
    y=np.array([EMOTIONS.index(r['label']) for r in rows])
    median=np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in x.T])
    x=np.where(np.isfinite(x),x,median)
    mean,sd=x.mean(0),x.std(0);sd[sd<1e-8]=1.
    z=np.column_stack((np.ones(len(x)),np.clip((x-mean)/sd,-5,5)))
    counts=np.bincount(y,minlength=12)
    people=Counter(r['participant'] for r in rows)
    # Equal participant mass, then inverse class-frequency, normalized once.
    weights=np.array([1/people[r['participant']] for r in rows])
    class_mass=np.bincount(y,weights=weights,minlength=12)
    weights/=class_mass[y]; weights/=weights.mean()
    gram=z.T@(z*weights[:,None])+np.diag([0.]+[float(alpha)]*len(features))
    beta=np.linalg.solve(gram,z.T@(np.eye(12)[y]*weights[:,None]))
    return dict(kind='participant_class_balanced_ridge_v3',features=list(features),median=median.tolist(),
                mean=mean.tolist(),sd=sd.tolist(),beta=beta.tolist(),counts=counts.tolist(),
                class_order=list(EMOTIONS),temperature=1.,alpha=float(alpha),normalization_scope='discovery_or_train_subjects_only')


def predict_ridge(model,rows):
    if model['class_order']!=list(EMOTIONS): raise ValueError('Ordre des classes invalide')
    if not rows: return np.empty((0,12))
    x=feature_matrix(rows,model['features'])
    x=np.where(np.isfinite(x),x,model['median'])
    z=np.column_stack((np.ones(len(x)),np.clip((x-model['mean'])/model['sd'],-5,5)))
    logits=z@np.asarray(model['beta'])/model['temperature']
    logits[:,np.array(model['counts'])==0]=-np.inf
    logits-=logits.max(1,keepdims=True)
    probability=np.exp(logits); return probability/probability.sum(1,keepdims=True)


def _evidence(rows,mask,label):
    return nf_evidence(rows,mask,np.array([r['label']==label for r in rows]))


def _passes(evidence,config):
    return (evidence['support']>=config.min_support and evidence['positive_subjects']>=config.min_subjects and
            evidence['lift']>=config.min_lift and evidence['improving_fraction']>=config.min_subject_fraction)


def propose_rules(discovery,features,config,seed):
    """Arbres one-vs-rest : chaque émotion peut proposer ses propres seuils.

    L'imputation sert uniquement à entraîner les arbres. Les masques de règles
    sont ensuite recalculés sur les valeurs réelles : manquant n'affirme aucune
    condition et ne peut pas devenir une règle de substitution.
    """
    from sklearn.ensemble import RandomForestClassifier
    if set(features)-set(predictor_fields(discovery)): raise ValueError('Features non physiques ou qualité interdites')
    x=feature_matrix(discovery,features)
    median=np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in x.T])
    prepared=np.where(np.isfinite(x),x,median)
    labels=np.array([r['label'] for r in discovery]); people=Counter(r['participant'] for r in discovery)
    subject_weight=np.array([1/people[r['participant']] for r in discovery]); subject_weight/=subject_weight.mean()
    predicates={}; paths={}
    for cls,emotion in enumerate(EMOTIONS):
        positive=labels==emotion
        if positive.sum()<config.min_support or not (~positive).any(): continue
        forest=RandomForestClassifier(n_estimators=config.trees,max_depth=config.max_depth,
                     min_samples_leaf=config.min_support,max_features='sqrt',class_weight='balanced_subsample',
                     random_state=seed+cls,n_jobs=1)
        forest.fit(prepared,positive,sample_weight=subject_weight)
        for estimator in forest.estimators_:
            tree=estimator.tree_
            def visit(node,conditions):
                if tree.feature[node]<0:
                    if not conditions or int(np.argmax(tree.value[node][0]))!=1: return
                    # Merge repeated tests of a field by keeping its tightest bounds.
                    bounds={}
                    for field,op,threshold in conditions:
                        old=bounds.get((field,op))
                        bounds[field,op]=threshold if old is None else (max(old,threshold) if op=='gt' else min(old,threshold))
                    keys=[]
                    for (field,op),threshold in sorted(bounds.items()):
                        pred=dict(field=field,op=op,value=float(threshold))
                        key='obs:'+nf_hash(pred)[:24];predicates[key]=pred; keys.append(key)
                    signature=(emotion,tuple(sorted(keys)))
                    paths[signature]=dict(id='r_'+nf_hash(signature)[:20],conclusion=emotion,conditions=sorted(keys))
                    return
                field=features[tree.feature[node]];threshold=float(tree.threshold[node])
                visit(tree.children_left[node],conditions+[(field,'lte',threshold)])
                visit(tree.children_right[node],conditions+[(field,'gt',threshold)])
            visit(0,[])
    catalog=dict(schema_version=1,features=list(features),predicates=predicates,extractor='habs_physical_temporal_v3',
                 identity='physical_features_no_latent_index',missing_policy='neither_gt_nor_lte_asserted',
                 threshold_scope='discovery_subjects_only')
    # Discovery-only ranking with marginal positive coverage and complexity cost.
    proposed=[]
    for emotion in EMOTIONS:
        pool=[]
        for rule in paths.values():
            if rule['conclusion']!=emotion: continue
            mask=nf_rule_mask(rule,discovery,catalog); ev=_evidence(discovery,mask,emotion)
            if _passes(ev,config): pool.append((rule,mask,ev))
        covered=np.zeros(len(discovery),bool);positive=labels==emotion
        for _ in range(min(config.max_candidates_per_class,len(pool))):
            def score(item):
                rule,mask,ev=item
                marginal=int((mask&positive&~covered).sum())
                return ((ev['subject_precision']-ev['subject_baseline'])*np.sqrt(max(marginal,0))/np.sqrt(len(rule['conditions'])),rule['id'])
            chosen=max(pool,key=score)
            rule,mask,ev=chosen;pool=[item for item in pool if item[0]['id']!=rule['id']]
            proposed.append(dict(rule,discovery=ev))
            covered|=mask&positive
    return catalog,proposed


def learn_symbolic(discovery,validation,features,config,seed=2026):
    import copy
    ds={r['participant'] for r in discovery};vs={r['participant'] for r in validation}
    if not ds or not vs or ds&vs: raise ValueError('Sujets discovery et validation disjoints requis')
    if any(r.get('label') not in EMOTIONS for r in discovery+validation): raise ValueError('Labels Emotion12 requis')
    catalog,candidates=propose_rules(discovery,features,config,seed)
    proposal_catalog=copy.deepcopy(catalog)
    # Context proposals are fixed from ALL discovery candidates before validating
    # any rule. Validation decides acceptance; it cannot trigger a new search.
    shortlist=[]; quotas=Counter()
    for r in candidates:
        if quotas[r['conclusion']]<config.rules_per_class:
            shortlist.append(r); quotas[r['conclusion']]+=1
    initial=dict(rules=[{k:r[k] for k in ('id','conclusion','conditions')} for r in shortlist],exceptions=[],preferences=[])
    relevant={p for r in shortlist for p in r['conditions']}
    catalog['predicates']={p:catalog['predicates'][p] for p in sorted(relevant)}
    # Context graph budget applies to final bounded rule list, but candidate
    # conditions for exceptions use a discovery-only quartile catalog extension.
    for field in features:
        values=np.array([r.get(field,np.nan) for r in discovery],float); values=values[np.isfinite(values)]
        if len(np.unique(values))<2: continue
        for threshold in np.unique(np.quantile(values,[.25,.5,.75])):
            for op in ('gt','lte'):
                pred=dict(field=field,op=op,value=float(threshold));catalog['predicates']['obs:'+nf_hash(pred)[:24]]=pred
    proposal_catalog['predicates'].update(catalog['predicates'])
    # Propose all contexts on the fixed discovery shortlist before validating
    # rules. Rejected roots and dependent exceptions are removed afterwards.
    contexts=cf_learn_contexts(initial,catalog,discovery,validation,
                dict(min_support=config.min_support,min_subjects=config.min_subjects,
                     exception_depth=config.exception_depth,max_preferences=config.max_preferences))
    selected=[];provenance=[];rejected=[];counts=Counter()
    for rule in shortlist:
        ev=_evidence(validation,nf_rule_mask(rule,validation,catalog),rule['conclusion'])
        keep=_passes(ev,config) and counts[rule['conclusion']]<config.rules_per_class
        entry=dict(id=rule['id'],discovery=rule['discovery'],validation=ev,accepted=keep)
        provenance.append(entry)
        if keep:
            selected.append({k:rule[k] for k in ('id','conclusion','conditions')});counts[rule['conclusion']]+=1
        else: rejected.append(entry)
    retained={r['id'] for r in selected}
    theory=dict(rules=selected,preferences=[],exceptions=[])
    for pref in contexts['theory']['preferences']:
        if {pref['winner'],pref['loser']}<=retained: theory['preferences'].append(pref)
    retained_preferences={p['id'] for p in theory['preferences']}
    kept_exceptions=set()
    for exc in contexts['theory']['exceptions']:
        targets={'rule':retained,'preference':retained_preferences,'exception':kept_exceptions}
        if exc['target'] in targets[exc['target_kind']]:
            theory['exceptions'].append(exc);kept_exceptions.add(exc['id'])
    theory['status']='DATA_DERIVED_EXPLORATORY_NOT_EXPERT_ZERO_SHOT'
    # Prune unused predicates so every trial solves only the actual graph.
    used={p for item in theory['rules']+theory['exceptions']+theory['preferences'] for p in item['conditions']}
    catalog['predicates']={p:catalog['predicates'][p] for p in sorted(used)}
    graph=nf_compile(theory,catalog)
    return dict(theory=theory,catalog=catalog,proposal_catalog=proposal_catalog,graph=graph,candidates=candidates,
                provenance=dict(discovery_subjects=sorted(ds),validation_subjects=sorted(vs),
                                rule_evidence=provenance,context_evidence=contexts['provenance'],
                                context_candidates=contexts['candidates'],rejected_contexts=contexts['rejected'],
                                recipe=asdict(config),missing_classes=[c for c in EMOTIONS if not counts[c]]))
