"""Exceptions imbriquées et préférences apprises, validation indépendante."""
from __future__ import annotations
import numpy as np
from .constants import EMOTIONS
from .reasoning import nf_hash
CF_RECIPE = {'min_support': 8, 'min_positive': 3, 'min_subjects': 2,
             'min_precision': .70, 'min_gain': .05, 'min_subject_fraction': .60,
             'exception_depth': 3, 'max_preferences': 64}


def nf_trial_id(row):
    return '|'.join(str(row.get(k,'')) for k in ('participant','day','marker','video'))


def nf_masks(catalog: dict, rows: list[dict]) -> tuple[list[str], np.ndarray]:
    keys = sorted(catalog['predicates'])
    values = {f: np.array([r.get(f, np.nan) for r in rows], float) for f in catalog['features']}
    masks = []
    for k in keys:
        p = catalog['predicates'][k]; x = values[p['field']]
        masks.append(np.isfinite(x) & ((x > p['value']) if p['op'] == 'gt' else (x <= p['value'])))
    return keys, np.asarray(masks, bool).reshape(len(keys), len(rows))


def nf_rule_mask(rule: dict, rows: list[dict], catalog: dict) -> np.ndarray:
    if not rule['conditions']:
        return np.ones(len(rows), bool)
    masks = []
    for key in rule['conditions']:
        p = catalog['predicates'][key]
        x = np.array([r.get(p['field'], np.nan) for r in rows], float)
        masks.append(np.isfinite(x) & ((x > p['value']) if p['op'] == 'gt' else (x <= p['value'])))
    return np.logical_and.reduce(masks)


def nf_evidence(rows: list[dict], mask: np.ndarray, positive: np.ndarray,
                *, ids: bool = False) -> dict:
    """Statistiques descriptives ; stabilité sur sujets, sans IC i.i.d. abusif."""
    good = mask & positive; bad = mask & ~positive
    support, count = int(mask.sum()), int(good.sum())
    people, group = np.unique([r['participant'] for r in rows], return_inverse=True)
    total = np.bincount(group, minlength=len(people))
    n = np.bincount(group, weights=mask, minlength=len(people))
    g = np.bincount(group, weights=good, minlength=len(people))
    pos = np.bincount(group, weights=positive, minlength=len(people))
    touched = n > 0
    precision = g[touched] / n[touched]
    baseline = pos[touched] / total[touched]
    improvements = precision > baseline
    positive_people = people[g > 0]
    sp = float(np.mean(precision)) if len(precision) else 0.
    base = float(np.mean(baseline)) if len(baseline) else 0.
    result = {'support': support, 'positive': count, 'negative': support - count,
              'precision': count / support if support else 0., 'subject_precision': sp,
              'subject_baseline': base, 'lift': sp / max(base, 1e-12),
              'subjects': len(precision), 'positive_subjects': len(positive_people),
              'improving_fraction': float(np.mean(improvements)) if len(improvements) else 0.}
    if ids:
        result.update(supporting_trials=[nf_trial_id(r) for r, ok in zip(rows, good) if ok],
                      counterexamples=[nf_trial_id(r) for r, ok in zip(rows, bad) if ok])
    return result


def cf_learn_contexts(theory, catalog, discovery, validation, config=None):
    """Candidats figés sur discovery ; validation indépendante en un seul passage.

    Un contexte invalide ne déclenche pas une recherche sur les labels de
    validation. Une paire où les deux conclusions sont fausses ne supervise
    aucune préférence. Les observations manquantes n'activent aucun contexte.
    """
    import copy
    recipe = dict(CF_RECIPE, **(config or {}))
    if not discovery or not validation:
        raise ValueError('Deux groupes de sujets non vides et disjoints sont requis')
    ds = {r['participant'] for r in discovery}; vs = {r['participant'] for r in validation}
    if ds & vs:
        raise ValueError('Les sujets discovery et validation doivent être disjoints')
    if any(r.get('label') not in EMOTIONS for r in discovery + validation):
        raise ValueError('Labels Emotion12 requis pour apprendre les corrections')
    if not 0 <= recipe['exception_depth'] <= 3:
        raise ValueError('Profondeur maximale des exceptions : 3')
    keys, masks = nf_masks(catalog, discovery)
    _, val_masks = nf_masks(catalog, validation)
    yd = np.array([r['label'] for r in discovery]); yv = np.array([r['label'] for r in validation])
    rules = theory['rules']
    dm = {r['id']: nf_rule_mask(r, discovery, catalog) for r in rules}
    vm = {r['id']: nf_rule_mask(r, validation, catalog) for r in rules}
    candidates, evidence, rejected = [], [], []

    def propose(domain, positive, item):
        if not domain.any() or not len(keys):
            return None
        base = float(positive[domain].mean())
        mm = masks & domain
        n = mm.sum(1); good = mm[:, positive].sum(1)
        precision = good / np.maximum(n, 1)
        score = (precision - base) * np.sqrt(good)
        score[(n < recipe['min_support']) | (good < recipe['min_positive']) |
              (precision < max(recipe['min_precision'], base + recipe['min_gain']))] = -np.inf
        if not np.isfinite(score).any():
            return None
        ix = int(np.argmax(score))
        record = dict(item, conditions=[keys[ix]], discovery_baseline=base,
                      discovery_precision=float(precision[ix]), discovery_support=int(n[ix]))
        candidates.append(record)
        return ix

    # Exception, exception à l'exception : alternance faux/vrai de la règle racine.
    for rule in rules:
        domain = dm[rule['id']].copy()
        target, kind = rule['id'], 'rule'
        for depth in range(1, recipe['exception_depth'] + 1):
            positive = (yd != rule['conclusion']) if depth % 2 else (yd == rule['conclusion'])
            eid = 'cf_x_' + nf_hash([rule['id'], depth])[:16]
            ix = propose(domain, positive, {'id': eid, 'kind': 'exception', 'target': target,
                        'target_kind': kind, 'root_rule': rule['id'], 'depth': depth})
            if ix is None:
                break
            domain &= masks[ix]
            target, kind = eid, 'exception'

    # Préférences conditionnelles : les deux orientations sont proposées sur
    # des contextes appris, plutôt qu'un ordre global constant entre règles.
    pair_domains = {}
    for i, left in enumerate(rules):
        for right in rules[i + 1:]:
            if left['conclusion'] == right['conclusion']:
                continue
            pair = (left['id'], right['id'])
            domain = dm[pair[0]] & dm[pair[1]] & np.isin(yd, [left['conclusion'], right['conclusion']])
            if domain.sum() < recipe['min_support']:
                continue
            pair_domains[pair] = (left, right)
            for winner, loser in ((left, right), (right, left)):
                pid = 'cf_p_' + nf_hash([winner['id'], loser['id']])[:16]
                propose(domain, yd == winner['conclusion'], {'id': pid, 'kind': 'preference',
                        'winner': winner['id'], 'loser': loser['id']})

    by_rule = {r['id']: r for r in rules}
    learned = copy.deepcopy(theory)
    learned.setdefault('exceptions', []); learned.setdefault('preferences', [])
    kept = {e['id'] for e in learned['exceptions']}
    context_domain_v = {}
    n_pref = 0
    for item in candidates:
        ix = keys.index(item['conditions'][0])
        if item['kind'] == 'exception':
            root = by_rule[item['root_rule']]
            domain = vm[root['id']].copy()
            if item['target_kind'] == 'exception':
                if item['target'] not in kept:
                    rejected.append({'id': item['id'], 'reason': 'parent_exception_not_validated'})
                    continue
                domain &= context_domain_v[item['target']]
            positive = (yv != root['conclusion']) if item['depth'] % 2 else (yv == root['conclusion'])
        else:
            a, b = by_rule[item['winner']], by_rule[item['loser']]
            domain = vm[a['id']] & vm[b['id']] & np.isin(yv, [a['conclusion'], b['conclusion']])
            positive = yv == a['conclusion']
        context = domain & val_masks[ix]
        ev = nf_evidence(validation, context, positive, ids=True)
        baseline = float(positive[domain].mean()) if domain.any() else 1.
        touched = sorted({r['participant'] for r, hit in zip(validation, context) if hit})
        fractions = []
        for person in touched:
            pm = np.array([r['participant'] == person for r in validation])
            fractions.append(float(positive[context & pm].mean()) > float(positive[domain & pm].mean()))
        stable = float(np.mean(fractions)) if fractions else 0.
        accepted = (ev['support'] >= recipe['min_support'] and
                    ev['positive'] >= recipe['min_positive'] and ev['positive_subjects'] >= recipe['min_subjects'] and
                    ev['precision'] >= max(recipe['min_precision'], baseline + recipe['min_gain']) and
                    stable >= recipe['min_subject_fraction'])
        if not accepted:
            rejected.append({'id': item['id'], 'reason': 'held_out_subject_support_precision_or_stability',
                             'validation': ev, 'validation_baseline': baseline, 'stability': stable})
            continue
        if item['kind'] == 'preference' and n_pref >= recipe['max_preferences']:
            rejected.append({'id': item['id'], 'reason': 'preference_budget'})
            continue
        if item['kind'] == 'exception':
            entity = {k: item[k] for k in ('id', 'conditions', 'target_kind', 'target')}
            learned['exceptions'].append(entity)
            kept.add(item['id']); context_domain_v[item['id']] = context
        else:
            entity = {k: item[k] for k in ('id', 'conditions', 'winner', 'loser')}
            learned['preferences'].append(entity); n_pref += 1
        evidence.append({'id': item['id'], 'kind': item['kind'], 'discovery_subjects': sorted(ds),
                         'validation_subjects': sorted(vs), 'validation': ev,
                         'validation_baseline': baseline, 'validation_stability': stable,
                         'discovery_precision': item['discovery_precision'],
                         'status': 'EXPLORATORY_INDEPENDENT_OF_OUTER_TEST'})
    return {'theory': learned, 'candidates': candidates, 'provenance': evidence,
            'rejected': rejected, 'recipe': recipe}
