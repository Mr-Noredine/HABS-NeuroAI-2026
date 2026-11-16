"""Noyau booléen NOESIS, compilateur et bundles partagés avec les expériences."""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from .constants import EMOTIONS
STATE_LABELS={(1,0):"IN",(0,1):"OUT",(0,0):"UNDEC",(1,1):"BOTH"}

def closed_completion(nodes, relations, premises, asserted):
    nodes, rels = set(nodes), list(relations)
    for rid, src, dst in rels:
        nodes.update((rid, src, dst))
    premises, asserted = set(premises), set(asserted)
    if not asserted <= premises or not premises <= nodes:
        raise ValueError("Les prémisses affirmées doivent être déclarées dans le graphe")
    if premises & ({r[0] for r in rels} | {r[2] for r in rels}):
        raise ValueError("Les prémisses doivent être des entités non attaquées")
    for p in sorted(premises):
        neg, attack, assertion, defence = (f"completion:{k}:{p}"
                                           for k in ("not", "alpha", "sigma", "beta"))
        nodes.update((neg, attack))
        rels.append((attack, neg, p))
        if p in asserted:
            nodes.update((assertion, defence))
            rels.append((defence, assertion, neg))
    return nodes, rels


def solve_fixed_point(nodes, relations) -> tuple[dict, int, bool]:
    nodes = set(nodes)
    for rid, src, dst in relations:
        nodes.update((rid, src, dst))
    incoming = {n: [] for n in nodes}
    for rid, src, dst in relations:
        incoming[dst].append((rid, src))
    state = {n: (0, 0) for n in nodes}
    limit = 2 * len(nodes) + 1
    for step in range(1, limit + 1):
        new = {}
        for node, inc in incoming.items():
            acc = all(state[s][1] or state[r][1] for r, s in inc)
            rej = any(state[s][0] and state[r][0] for r, s in inc)
            i, o = state[node]
            new[node] = (int(i or acc), int(o or rej))
        if new == state:
            return new, step, True
        state = new
    return state, limit, False


def noesis_fixed_point(nodes: set[str], relations: list[tuple[str, str, str]],
                       facts: dict[str, bool]) -> dict:
    asserted = {k for k, v in facts.items() if v}
    graph_nodes, rels = closed_completion(set(nodes) | set(facts), relations,
                                          set(facts), asserted)
    states, iterations, reached = solve_fixed_point(graph_nodes, rels)
    return {"states": {n: STATE_LABELS[v] for n, v in sorted(states.items())
                       if not n.startswith("completion:")},
            "iterations": iterations, "fixed_point_reached": reached}


def nf_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def nf_verify(graph: dict, catalog: dict) -> dict:
    """Refuser un graphe incompatible AVANT la complétion (NOESIS v6, §5.1)."""
    if graph.get('schema_version') != 1 or catalog.get('schema_version') != 1:
        raise ValueError('Version de graphe/catalogue incompatible')
    semantics = {'operator': 'U1_boolean', 'initial_state': [0, 0],
                 'premise_policy': 'closed_completion_def23', 'clamps': []}
    if graph.get('semantics') != semantics or graph.get('class_order') != list(EMOTIONS):
        raise ValueError('Sémantique ou ordre des classes incompatible')
    ns = graph['nodes']; ids = [n['id'] for n in ns]
    if len(ids) != len(set(ids)) or any(not n or n.startswith('completion:') for n in ids):
        raise ValueError('Identifiants dupliqués ou réservés')
    kinds = {n['id']: n['kind'] for n in ns}
    rels = graph['relations']; rid = {r['id'] for r in rels}
    if len(rid) != len(rels) or rid != {n for n, k in kinds.items() if k == 'relation'}:
        raise ValueError('Toute relation doit être un nœud distinct réifié')
    for r in rels:
        if r['source'] not in kinds or r['target'] not in kinds or r['source'] in rid:
            raise ValueError('Extrémité absente ou source non entité')
    premises = set(graph['premises'])
    if len(premises) != len(graph['premises']) or not premises <= set(ids):
        raise ValueError('Prémisses invalides')
    if premises & (rid | {r['target'] for r in rels}):
        raise ValueError('Prémisses attaquées avant complétion')
    if premises != set(catalog['predicates']):
        raise ValueError('Prémisses/catalogue désaccordés')
    for name, pred in catalog['predicates'].items():
        if (pred['field'] not in catalog['features'] or pred['op'] not in ('gt', 'lte')
                or not np.isfinite(pred['value']) or kinds.get(name) != 'observation'):
            raise ValueError('Prédicat invalide')
    if set(graph['candidates']) != set(EMOTIONS) or any(
            kinds.get(n) != 'candidate' for n in graph['candidates'].values()):
        raise ValueError('Douze candidats distincts requis')
    if len(set(graph['candidates'].values())) != 12:
        raise ValueError('Candidats dupliqués')
    return {'nodes': len(ids), 'relations': len(rels), 'premises': len(premises),
            'reified': True, 'entity_sources': True, 'classes': 12}


def nf_compile(theory: dict, catalog: dict) -> dict:
    """Compiler AND, soutien par double attaque et exceptions de tout ordre fini.

    Les conflits sont l'ontologie de la tâche mono-étiquette, jamais une loi
    biologique apprise. Une préférence attaque une relation NON clampée.
    """
    nodes, relations = {}, []
    def node(name, kind):
        if name in nodes:
            raise ValueError(f'Identifiant dupliqué : {name}')
        nodes[name] = {'id': name, 'kind': kind}
        return name
    def attack(name, source, target):
        node(name, 'relation')
        relations.append({'id': name, 'source': source, 'target': target})
    for p in sorted(catalog['predicates']):
        node(p, 'observation')
    rules = theory.get('rules', []); exceptions = theory.get('exceptions', [])
    preferences = theory.get('preferences', [])
    ids = [x['id'] for x in rules + exceptions + preferences]
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', i) for i in ids):
        raise ValueError('IDs de théorie invalides ou dupliqués')
    by_rule = {r['id']: r for r in rules}
    by_exception = {r['id']: r for r in exceptions}
    by_preference = {r['id']: r for r in preferences}
    def argument(item, kind):
        arg = node('arg:' + item['id'], kind)
        conditions = item['conditions']
        if len(set(conditions)) != len(conditions) or not set(conditions) <= set(catalog['predicates']):
            raise ValueError('Conditions inconnues ou dupliquées')
        for j, p in enumerate(conditions):
            # Un bloqueur PAR CONJOINT : un bloqueur partagé serait un OR.
            blocker = node(f'block:{item["id"]}:{j}', 'applicability_blocker')
            attack(f'enable:{item["id"]}:{j}', p, blocker)
            attack(f'require:{item["id"]}:{j}', blocker, arg)
        return arg
    candidates = {}
    for emotion in EMOTIONS:
        candidates[emotion] = node('candidate:' + emotion, 'candidate')
        blocker = node('unsupported:' + emotion, 'decision_blocker')
        attack('default:' + emotion, blocker, candidates[emotion])
    for rule in rules:
        if rule['conclusion'] not in EMOTIONS or not rule['conditions']:
            raise ValueError('Règle émotionnelle sans condition/conclusion admissible')
        arg = argument(rule, 'emotion_argument')
        attack('support:' + rule['id'], arg, 'unsupported:' + rule['conclusion'])
    for a in rules:
        for b in rules:
            if a['conclusion'] != b['conclusion']:
                attack(f'conflict:{a["id"]}:{b["id"]}', 'arg:' + a['id'], 'arg:' + b['id'])
    for pref in preferences:
        winner, loser = pref['winner'], pref['loser']
        if (winner not in by_rule or loser not in by_rule or
                by_rule[winner]['conclusion'] == by_rule[loser]['conclusion']):
            raise ValueError('Préférence sans conflit admissible')
        arg = argument(pref, 'preference_argument')
        attack('effect:' + pref['id'], arg, f'conflict:{loser}:{winner}')
    for exc in exceptions:
        kind, target = exc['target_kind'], exc['target']
        if kind == 'rule' and target in by_rule:
            dst = 'arg:' + target
        elif kind == 'preference' and target in by_preference:
            dst = 'effect:' + target
        elif kind == 'exception' and target in by_exception:
            dst = 'effect:' + target
        else:
            raise ValueError('Cible d’exception inconnue')
        arg = argument(exc, 'exception_argument')
        attack('effect:' + exc['id'], arg, dst)
    graph = {'schema_version': 1, 'status': theory.get('status', 'COMPILED_THEORY'),
             'semantics': {'operator': 'U1_boolean', 'initial_state': [0, 0],
                           'premise_policy': 'closed_completion_def23', 'clamps': []},
             'class_order': list(EMOTIONS), 'nodes': sorted(nodes.values(), key=lambda n: n['id']),
             'relations': sorted(relations, key=lambda r: r['id']), 'premises': sorted(catalog['predicates']),
             'candidates': candidates, 'argument_conclusions': {'arg:' + r['id']: r['conclusion'] for r in rules},
             'theory': theory, 'catalog_sha256': nf_hash(catalog),
             'ontology': 'mutual_exclusion_of_final_labels_not_emotional_states'}
    nf_verify(graph, catalog)
    return graph


def nf_asserted(catalog: dict, facts: dict) -> set[str]:
    asserted = set()
    for name, pred in catalog['predicates'].items():
        try:
            value = float(facts.get(pred['field'], np.nan))
        except (ValueError, TypeError):
            continue
        if np.isfinite(value) and (value > pred['value'] if pred['op'] == 'gt' else value <= pred['value']):
            asserted.add(name)
    return asserted


def nf_infer(graph: dict, catalog: dict, facts: dict, *, detail: bool = True) -> dict:
    """Instancier des observations, résoudre depuis ⊥, rendre l'abstention explicite.

    Le chargeur/compilateur vérifie le schéma une fois ; le catalogue est lié au
    graphe à chaque appel pour éviter la réinterprétation silencieuse des seuils.
    """
    if graph['catalog_sha256'] != nf_hash(catalog):
        raise ValueError('Catalogue différent de celui du graphe')
    asserted = nf_asserted(catalog, facts)
    relations = [(r['id'], r['source'], r['target']) for r in graph['relations']]
    nodes, completed = closed_completion({n['id'] for n in graph['nodes']}, relations,
                                         graph['premises'], asserted)
    states, iterations, reached = solve_fixed_point(nodes, completed)
    if not reached or any(s == (1, 1) for s in states.values()):
        raise RuntimeError('Violation du point fixe booléen NOESIS')
    accepted = [c for c in EMOTIONS if states[graph['candidates'][c]] == (1, 0)]
    undecided = any(states[a] == (0, 0) for a in graph['argument_conclusions'])
    result = {'decision': accepted[0] if len(accepted) == 1 else 'ABSTAIN',
              'reason': 'unique_conclusion' if len(accepted) == 1 else
                        'incompatible_conclusions' if accepted else
                        'unresolved_conflict' if undecided else 'insufficient_evidence',
              'accepted_classes': accepted, 'iterations': iterations, 'fixed_point_reached': reached}
    if detail:
        result.update(asserted=sorted(asserted), states={n: list(states[n]) for n in sorted(states)},
                      effective_relations=[r for r, src, _ in completed if states[src][0] and states[r][0]],
                      accepted_arguments=[a for a in graph['argument_conclusions'] if states[a] == (1, 0)])
    return result


def nf_save(out_dir: Path, graph: dict, catalog: dict, provenance: dict, perception: dict) -> None:
    """JSON sans code exécutable ; manifeste écrit en dernier, hachages canoniques."""
    nf_verify(graph, catalog)
    if graph['catalog_sha256'] != nf_hash(catalog):
        raise ValueError('Catalogue incompatible')
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {'expertise_graph.json': graph, 'concept_catalog.json': catalog,
             'graph_provenance.json': provenance, 'perception.json': perception}
    manifest = {'schema_version': 1, 'class_order': list(EMOTIONS),
                'files': {name: nf_hash(value) for name, value in files.items()}}
    for name, value in {**files, 'bundle.json': manifest}.items():
        tmp = out_dir / (name + '.tmp')
        tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
        tmp.replace(out_dir / name)


def nf_load(out_dir: Path) -> dict:
    manifest = json.loads((out_dir / 'bundle.json').read_text())
    expected = {'expertise_graph.json', 'concept_catalog.json', 'graph_provenance.json', 'perception.json'}
    if (manifest.get('schema_version') != 1 or manifest.get('class_order') != list(EMOTIONS)
            or set(manifest.get('files', {})) != expected):
        raise ValueError('Manifeste de bundle incompatible')
    values = {}
    for name, digest in manifest['files'].items():
        value = json.loads((out_dir / name).read_text())
        if nf_hash(value) != digest:
            raise ValueError(f'Intégrité du bundle : {name}')
        values[name] = value
    graph, cat = values['expertise_graph.json'], values['concept_catalog.json']
    nf_verify(graph, cat)
    if graph['catalog_sha256'] != nf_hash(cat):
        raise ValueError('Catalogue incompatible avec le graphe')
    return {'graph': graph, 'catalog': cat, 'provenance': values['graph_provenance.json'],
            'perception': values['perception.json'], 'manifest': manifest}


class PreparedReasoner:
    """Même complétion et U1 booléen, indices préparés et essais par petits lots.

    Les défenses sigma/beta absentes sont des emplacements inertes : leur arête
    est masquée quand la prémisse n'est pas affirmée. Aucune attaque de conflit
    n'est retirée et aucun nombre maximal d'itérations arbitraire n'est imposé.
    """
    def __init__(self,graph,catalog):
        import copy
        nf_verify(graph,catalog)
        if graph['catalog_sha256']!=nf_hash(catalog): raise ValueError('Catalogue incompatible')
        self.graph,self.catalog=copy.deepcopy(graph),copy.deepcopy(catalog)
        self.premises=sorted(graph['premises'])
        base=[(r['id'],r['source'],r['target']) for r in graph['relations']]
        nodes,edges=closed_completion({n['id'] for n in graph['nodes']},base,self.premises,self.premises)
        self.names=sorted(nodes); index={n:i for i,n in enumerate(self.names)}
        self.src=np.array([index[s] for r,s,t in edges],int)
        self.rel=np.array([index[r] for r,s,t in edges],int)
        self.dst=np.array([index[t] for r,s,t in edges],int)
        pos={p:i for i,p in enumerate(self.premises)}
        self.beta_edges=np.array([j for j,(r,s,t) in enumerate(edges) if r.startswith('completion:beta:')],int)
        self.beta_pred=np.array([pos[edges[j][2].removeprefix('completion:not:')] for j in self.beta_edges],int)
        self.candidates=np.array([index[graph['candidates'][c]] for c in EMOTIONS],int)
        self.arguments=np.array([index[a] for a in graph['argument_conclusions']],int)

    def infer_many(self,rows,*,detail=False):
        if not rows: return []
        asserted=[nf_asserted(self.catalog,row) for row in rows]
        truth=np.array([[p in a for p in self.premises] for a in asserted],bool)
        edge_mask=np.ones((len(rows),len(self.src)),bool)
        edge_mask[:,self.beta_edges]=truth[:,self.beta_pred]
        incoming=np.zeros((len(rows),len(self.names)),bool); outgoing=incoming.copy()
        for step in range(1,2*len(self.names)+2):
            disabled=outgoing[:,self.src]|outgoing[:,self.rel]|~edge_mask
            effective=incoming[:,self.src]&incoming[:,self.rel]&edge_mask
            accept=np.ones_like(incoming); reject=np.zeros_like(outgoing)
            np.logical_and.at(accept.T,self.dst,disabled.T)
            np.logical_or.at(reject.T,self.dst,effective.T)
            accept|=incoming; reject|=outgoing
            if np.array_equal(accept,incoming) and np.array_equal(reject,outgoing): break
            incoming,outgoing=accept,reject
        else: raise RuntimeError('NOESIS : borne de convergence dépassée')
        if (incoming&outgoing).any(): raise RuntimeError('NOESIS : état BOTH inattendu')
        results=[]
        for i in range(len(rows)):
            accepted=[c for c,k in zip(EMOTIONS,self.candidates) if incoming[i,k] and not outgoing[i,k]]
            undecided=bool((~incoming[i,self.arguments]&~outgoing[i,self.arguments]).any())
            result=dict(decision=accepted[0] if len(accepted)==1 else 'ABSTAIN',
                        reason='unique_conclusion' if len(accepted)==1 else 'incompatible_conclusions' if accepted else
                               'unresolved_conflict' if undecided else 'insufficient_evidence',
                        accepted_classes=accepted,iterations=step,fixed_point_reached=True)
            if detail:
                absent={f'completion:{kind}:{p}' for p in self.premises if p not in asserted[i] for kind in ('sigma','beta')}
                result['states']={n:[int(incoming[i,j]),int(outgoing[i,j])] for j,n in enumerate(self.names) if n not in absent}
                result['asserted']=sorted(asserted[i])
                result['accepted_arguments']=[a for a in self.graph['argument_conclusions'] if result['states'][a]==[1,0]]
            results.append(result)
        return results

    def infer(self,facts,*,detail=False):
        return self.infer_many([facts],detail=detail)[0]
