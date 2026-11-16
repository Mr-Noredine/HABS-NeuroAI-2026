#!/usr/bin/env python3
"""KAIROS-Anchor 8 : argumentation réifiée et Datalog signé, via graph_curator.

Conversion de KAIROS_Anchor8.ipynb. Les solveurs, corpus et métriques sont
conservés ; graph_curator fournit les appels Gemini ou NVIDIA.
Un certificat garantit la décision relative à la formalisation, pas sa fidélité
au texte ou au monde. Aucun entraînement ni sélection selon les labels.

Exemples (depuis ce dépôt) :
  ~/HABS/.venv/bin/python KAIROS_Anchor8.py --self-test
  ~/HABS/.venv/bin/python KAIROS_Anchor8.py --quick --no-proofwriter --limit 2
  ~/HABS/.venv/bin/python KAIROS_Anchor8.py
  ~/HABS/.venv/bin/python KAIROS_Anchor8.py --provider nvidia

Dépendances : requirements-kairos.txt (aucune installation automatique).
Clés : ~/.config/habs/gemini_key ou nvidia_key ; --key-file pour changer.
Résultats : out/kairos_anchor8/<hash>/, reprise avec la même commande.
Références : ProofWriter https://aclanthology.org/2021.findings-acl.317/ ;
NOESIS v7, Def. 4.1 (fragment booléen de CDLFP).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import re
import shutil
import sys
import time
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

SEED = 2026
HOLDOUT_SEEDS = (8317, 19273)
MAX_ANCHOR = 272
NEW_GRAPHS = 64
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_AGENT_PATH = Path.home() / "HABS" / "graph_curator" / "agent.py"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "out" / "kairos_anchor8"


"""Exact finite binary fragment of NOESIS v7 and finite signed Datalog."""
import itertools
import json
import re

LABELS = ("undecided", "accepted", "rejected")


def parse_json(raw):
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    raw = re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", raw, flags=re.I)
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("expected object")
    return obj


def ground_labels(nodes, edges):
    """Independent Dung work-list implementation (least complete labelling)."""
    from collections import deque
    pending = {v:0 for v in nodes}
    follow = {v:[] for v in nodes}
    for a,b in set(map(tuple,edges)):
        pending[b] += 1
        follow[a].append(b)
    label = dict.fromkeys(nodes, "undecided")
    queue = deque(v for v in nodes if pending[v] == 0)
    while queue:
        u = queue.popleft()
        if label[u] != "undecided":
            continue
        label[u] = "accepted"
        for v in follow[u]:
            if label[v] != "undecided":
                continue
            label[v] = "rejected"
            for w in follow[v]:
                pending[w] -= 1
                if pending[w] == 0 and label[w] == "undecided":
                    queue.append(w)
    return label


def topology(entities, relations):
    if len(set(entities)) != len(entities) or any(not isinstance(v,str) or not v for v in entities):
        raise ValueError("invalid entities")
    if any(len(r)!=3 or any(not isinstance(v,str) or not v for v in r) for r in relations):
        raise ValueError("invalid relation triple")
    ids = [r[0] for r in relations]
    nodes = list(entities)+ids
    if len(set(nodes)) != len(nodes) or len(nodes)>512:
        raise ValueError("duplicate node or graph too large")
    incoming = {v:[] for v in nodes}
    for r,s,t in relations:
        if s not in incoming or t not in incoming:
            raise ValueError("unknown relation endpoint")
        incoming[t].append((r,s))
    return nodes,incoming


def flatten(entities, relations):
    """NOESIS v7 Def. 4.1: five attacks and three auxiliaries per relation."""
    nodes,_ = topology(entities,relations)
    edges=[]
    for r,s,t in relations:
        a,b,y = ("@src",r),("@rel",r),("@fire",r)
        nodes.extend((a,b,y)); edges.extend(((s,a),(r,b),(a,y),(b,y),(y,t)))
    return nodes,edges


def dialectic(entities, relations, query):
    """CDLFP for w=1, unclamped: exact Boolean two-channel Kleene iteration."""
    nodes, incoming = topology(entities,relations)
    if query not in incoming:
        raise ValueError("unknown query")
    I,O=set(),set()
    ranks={}
    for t in range(len(nodes)+1):
        # An attack fires iff its source AND its relation node are IN.
        # It is disabled iff its source OR its relation node is OUT.
        a={v for v in nodes if all(r in O or s in O for r,s in incoming[v])}
        b={v for v in nodes if any(r in I and s in I for r,s in incoming[v])}
        if a&b or not I<=a or not O<=b:
            raise AssertionError("incoherent Kleene step")
        if (a,b)==(I,O):
            break
        for v in (a-I)|(b-O):
            ranks[v]=t
        I,O=a,b
    else:
        raise AssertionError("finite binary convergence failed")
    labels={v:"accepted" if v in I else "rejected" if v in O else "undecided" for v in nodes}
    ref=ground_labels(*flatten(entities,relations))
    if any(ref[v]!=labels[v] for v in nodes):
        raise AssertionError("flattening mismatch")
    proof={}
    for v in nodes:
        if v in I:
            proof[v]={"rank":ranks[v],"disabled":[[r,s,r if r in O and (s not in O or ranks[r]<=ranks[s]) else s] for r,s in incoming[v]]}
            if any(ranks[w]>=ranks[v] for _,_,w in proof[v]["disabled"]):
                raise AssertionError("invalid IN witness")
        elif v in O:
            r,s=min(((r,s) for r,s in incoming[v] if r in I and s in I),key=lambda x:max(ranks[x[0]],ranks[x[1]]))
            if max(ranks[r],ranks[s])>=ranks[v]:
                raise AssertionError("invalid OUT witness")
            proof[v]={"rank":ranks[v],"firing":[r,s]}
    return {"prediction":labels[query],"verified":True,"labels":labels,
            "ranks":ranks,"proof":proof,"query":query}


def validate_provenance(text, relations):
    norm=lambda x:" ".join(x.casefold().split())
    return all(isinstance(r.get("evidence"),str) and bool(norm(r["evidence"]))
               and norm(r["evidence"]) in norm(text) for r in relations)


ATOM = re.compile(r"(!?)([a-z][a-z0-9_]*)\s*\(\s*(\??[a-z][a-z0-9_]*(?:\s*,\s*\??[a-z][a-z0-9_]*)*)\s*\)")


def atom(s):
    if not isinstance(s,str) or not (m:=ATOM.fullmatch(s.strip().lower())):
        raise ValueError("invalid literal: "+str(s))
    return m[1]+m[2],tuple(x.strip() for x in m[3].split(","))


def literal(a):
    return a[0]+"("+",".join(a[1])+")"


def opposite(a):
    return (a[0][1:] if a[0].startswith("!") else "!"+a[0],a[1])


def variables(a):
    return {x for x in a[1] if x.startswith("?")}


def horn(obj, max_ground=100_000):
    """Function-free range-restricted signed Datalog, open-world semantics."""
    facts,rules=obj["facts"],obj["rules"]
    if not isinstance(facts,list) or not isinstance(rules,list) or len(facts)>1000 or len(rules)>500:
        raise ValueError("invalid program size")
    fs={atom(x) for x in facts}; q=atom(obj["query"])
    if any(variables(a) for a in fs|{q}):
        raise ValueError("query and facts must be ground")
    parsed=[]
    arity={}
    atoms=fs|{q}
    for rule in rules:
        if not isinstance(rule,dict) or not isinstance(rule.get("if"),list) or not rule["if"]:
            raise ValueError("malformed rule")
        body=tuple(atom(x) for x in rule["if"]); head=atom(rule["then"])
        vs=set().union(*(variables(a) for a in body))
        if not variables(head)<=vs:
            raise ValueError("unsafe head variable")
        parsed.append((body,head,sorted(vs))); atoms.update(body); atoms.add(head)
    for p,args in atoms:
        k=p.lstrip("!")
        if k in arity and arity[k]!=len(args):
            raise ValueError("inconsistent predicate arity")
        arity[k]=len(args)
    domain=sorted({x for _,args in atoms for x in args if not x.startswith("?")})
    ground=[]
    for i,(body,head,vs) in enumerate(parsed):
        if len(ground)+len(domain)**len(vs)>max_ground:
            raise ValueError("grounding limit")
        for values in itertools.product(domain,repeat=len(vs)):
            sub=dict(zip(vs,values))
            bind=lambda a:(a[0],tuple(sub.get(x,x) for x in a[1]))
            ground.append((tuple(map(bind,body)),bind(head),i))
    proof={a:{"kind":"fact","rank":0} for a in fs}
    while True:
        before=len(proof)
        for body,head,i in ground:
            if head not in proof and all(a in proof for a in body):
                proof[head]={"kind":"rule","rank":1+max(proof[a]["rank"] for a in body),
                             "rule_index":i,"premises":[literal(a) for a in body]}
        if len(proof)==before:
            break
    # Closure + strict finite derivation witnesses characterize the least model.
    assert all(h in proof for b,h,_ in ground if all(a in proof for a in b))
    witnesses={(b,h,i) for b,h,i in ground}
    for h,v in proof.items():
        if v["kind"]=="fact":
            assert h in fs and v["rank"]==0
        else:
            b=tuple(map(atom,v["premises"]))
            assert (b,h,v["rule_index"]) in witnesses and all(proof[a]["rank"]<v["rank"] for a in b)
    yes,no=q in proof,opposite(q) in proof
    return {"prediction":None if yes and no else "true" if yes else "false" if no else "unknown",
            "verified":True,"query":literal(q),"proof":{literal(a):v for a,v in proof.items()},
            "ground_rules":len(ground),"inconsistent":yes and no}


import unittest



class Anchor8Tests(unittest.TestCase):
    def test_universal_binary_and_negation(self):
        obj = {"facts":["likes(alice, bob)","kind(bob)"],
               "rules":[{"if":["likes(?x, ?y)","kind(?y)"],"then":"!angry(?x)"}],
               "query":"angry(alice)"}
        r = horn(obj)
        self.assertEqual(r["prediction"], "false")
        self.assertTrue(r["verified"])
        self.assertEqual(r["proof"]["!angry(alice)"]["rank"],1)

    def test_shared_variable_join(self):
        r = horn({"facts":["likes(a,b)","kind(c)"],
                  "rules":[{"if":["likes(?x,?y)","kind(?y)"],"then":"happy(?x)"}],
                  "query":"happy(a)"})
        self.assertEqual(r["prediction"],"unknown")

    def test_inconsistency_and_unsafe_rule(self):
        self.assertIsNone(horn({"facts":["p(a)","!p(a)"],"rules":[],"query":"p(a)"})["prediction"])
        with self.assertRaises(ValueError):
            horn({"facts":["p(a)"],"rules":[{"if":["p(?x)"],"then":"p(?y)"}],"query":"p(a)"})
        with self.assertRaises(ValueError):
            horn({"facts":["p(?x)"],"rules":[],"query":"p(a)"})

    def test_recursive_closure_and_signed_query(self):
        r = horn({"facts":["edge(a,b)","edge(b,c)"],
                  "rules":[{"if":["edge(?x,?y)"],"then":"reach(?x,?y)"},
                           {"if":["reach(?x,?y)","edge(?y,?z)"],"then":"reach(?x,?z)"}],
                  "query":"!reach(a,c)"})
        self.assertEqual(r["prediction"],"false")
        self.assertTrue(r["verified"])
        self.assertGreaterEqual(r["proof"]["reach(a,c)"]["rank"],2)

    def test_meta_attack_and_relation_source(self):
        rel=[("r1","A","B"),("r2","C","r1"),("r3","r1","D")]
        r=dialectic(["A","B","C","D"],rel,"B")
        self.assertEqual(r["prediction"],"accepted")
        self.assertEqual(r["labels"]["r1"],"rejected")
        self.assertEqual(r["labels"]["D"],"accepted")
        self.assertTrue(r["verified"])
        nodes,edges=flatten(["A","B","C","D"],rel)
        self.assertEqual(ground_labels(nodes,edges)["B"],"accepted")

    def test_cycles(self):
        r=dialectic(["A","B"],[("r1","A","B"),("r2","B","A")],"A")
        self.assertEqual(r["prediction"],"undecided")
        self.assertTrue(r["verified"])

    def test_invalid_relation_and_provenance(self):
        with self.assertRaises(ValueError):
            dialectic(["A","B"],[("r1","Ghost","B")],"B")
        with self.assertRaises(ValueError):
            dialectic(["A"],[("r1","A","A"),("r1","A","A")],"A")
        self.assertTrue(validate_provenance("Alice criticizes Bob.",[{"evidence":"criticizes Bob"}]))
        self.assertFalse(validate_provenance("Alice greets Bob.",[{"evidence":"criticizes Bob"}]))


"""Benchmark and proof-guided text output; no model dependencies."""
import random
import hashlib
import time
from collections import Counter

DUNG = ("accepted","rejected","undecided")
HORN = ("true","false","unknown")


def fresh_cases(seed, n_flat=96, n_meta=48):
    rng=random.Random(seed)
    names="Arden Blair Casey Drew Ellis Flynn Gray Haven Indigo Joss Kiran Lane Morgan Nova Oak Perry Quinn Rowan Sage Teal Val Wynn Xen Yael".split()
    rows=[]
    for i in range(n_flat+n_meta):
        ns=rng.sample(names,5)
        a,b,c,d,e=ns
        if i<n_flat:
            # Independent held-out linguistic templates and topology patterns.
            pairs=[(b,a)]
            typ=i%6
            if typ==1:pairs.append((c,b))
            if typ==2:pairs.append((a,b))
            if typ==3:pairs.extend(((a,b),(c,b)))
            if typ==4:pairs=[]
            if typ==5:pairs.extend(((c,b),(d,c)))
            templates=[
                lambda s,t:f"In {s}'s assessment, the conclusion put forward by {t} cannot be sustained.",
                lambda s,t:f"The reasoning advanced by {t} fails to persuade {s}.",
                lambda s,t:f"According to {s}, the case made by {t} rests on a mistaken premise.",
                lambda s,t:f"{s} finds a fatal flaw in the argument presented by {t}."
            ]
            parts=[rng.choice(templates)(s,t) for s,t in pairs]
            parts.extend([f"{e} does not dispute the position of {a}.",f"{d} attends the hearing."])
            parts.extend(f"{x} presents a position." for x in ns)
            rng.shuffle(parts)
            rel=[(f"r{k+1}",s,t) for k,(s,t) in enumerate(pairs)]
            g=ground_labels(ns,pairs)[a]
            rows.append(dict(id=f"fresh-{i:03}",group="implicit_holdout",split="holdout",
                             text=" ".join(parts),query=a,names=ns,gold=g,gold_relations=rel,meta=False))
        else:
            typ=i%6
            rel=[("r1",b,a)]
            if typ==0:rel += [("r2",c,"r1")]
            if typ==1:rel += [("r2",c,"r1"),("r3",d,"r2")]
            if typ==2:rel += [("r2",a,b)]
            if typ==3:rel += [("r2","r1",c),("r3",d,"r1")]
            if typ==4:rel += [("r2",c,"r1"),("r3","r2","r1")]
            if typ==5:rel += [("r2","r1",c),("r3","r2","r1")]
            parts=[f"{r}: {s} challenges {t}." for r,s,t in rel]
            parts.extend(f"{x} presents a position." for x in ns)
            rng.shuffle(parts)
            q=c if typ==3 else a
            g=ground_labels(*flatten(ns,rel))[q]
            rows.append(dict(id=f"meta-{i:03}",group="meta_"+str(typ),split="holdout",
                             text=" ".join(parts),query=q,names=ns,gold=g,gold_relations=rel,meta=True))
    return rows


def object_schema(props):
    return {"type":"object","properties":props,"required":list(props),"additionalProperties":False}


STRING={"type":"string"}
ARRAY=lambda item:{"type":"array","items":item}
def status_schema(labels):return {"type":"string","enum":list(labels)}
SCHEMAS={
    "dung_direct":object_schema({"status":status_schema(DUNG)}),
    "dung_formal":object_schema({"relations":ARRAY(object_schema(
        {"id":STRING,"source":STRING,"target":STRING,"evidence":STRING})),"status":status_schema(DUNG)}),
    "horn_direct":object_schema({"status":status_schema(HORN)}),
    "horn_formal":object_schema({"facts":ARRAY(STRING),"rules":ARRAY(object_schema(
        {"if":ARRAY(STRING),"then":STRING})),"query":STRING,"status":status_schema(HORN)})
}


def prompt(c, task, formal):
    if task=="dung":
        semantics=("Each named person's position is a node. An attack is a directed rejection of a position or of an attack itself. "
                   "An explicitly named relation r1 is a node too. Every attack has a source and a target, which can be entities or relation IDs. "
                   "Start all nodes undecided. An attack fires only when its source AND its relation node are accepted; "
                   "it is disabled when either is rejected. A node is accepted when every incoming attack is disabled, "
                   "rejected when at least one fires, otherwise undecided. Iterate until stable. "
                   "Negated, hypothetical or merely neutral/supporting statements are not attacks. "
                   "Interpret implicit criticism: 'The reasoning of Ana fails to convince Ben' means Ben attacks Ana, not the reverse.")
        instruction=("Return JSON with relations and status. Each relation has id, source, target, evidence (an exact short quotation from the text). "
                     "Copy explicit IDs exactly; otherwise assign unique r1,r2,... in textual order. "
                     "Include every actual attack, even one that is defeated. Do not turn support or negation into attacks. "
                     "Choose the status yourself. Empty relations are allowed."
                     if formal else "Return JSON with status only.")
        return f"{semantics}\nNodes (positions): {json.dumps(c['names'])}\nText: {c['text']}\nQuery: {c['query']}\n{instruction}"
    semantics=("Open-world logic: true if the statement follows, false if its explicit negation follows, unknown otherwise. "
               "Do not assume missing facts are false. Use only given facts and rules.")
    instruction=("Translate to compact signed function-free Datalog, without deriving new facts or expanding universal rules. "
                 "Use lowercase predicates and constants, ! for explicit negation, and ?x, ?y for variables. "
                 "Example: 'Alice likes Bob' -> likes(alice,bob); 'Everyone who likes Bob is not angry' -> "
                 "{\"if\":[\"likes(?x,bob)\"],\"then\":\"!angry(?x)\"}. "
                 "Keep subject/object order and use the same variable for the same individual in a rule. "
                 "Use predicate names consistently (e.g. likes, not like/likes interchangeably). "
                 "Return JSON with facts (list of original ground literals), rules (list of if/then objects), query (literal for the exact statement), "
                 "and status (your answer). Do not ground rules yourself or include derived facts." if formal else "Return JSON with status only.")
    return f"{semantics}\nTheory: {c['text']}\nStatement: {c['query']}\n{instruction}"


def record(c,arm,raw,seconds,prediction=None,**kw):
    return dict(id=c["id"],group=c["group"],split=c["split"],gold=c["gold"],arm=arm,raw=raw,seconds=seconds,
                prediction=prediction,valid=prediction is not None,**kw)


def decode(c,task,formal,raw,seconds,arm_prefix="Gemini"):
    labels=DUNG if task=="dung" else HORN
    arm=arm_prefix+("_formal" if formal else "_direct")
    hybrid="KAIROS_reified" if task=="dung" else "KAIROS_Horn"
    try:
        obj=parse_json(raw)
    except (TypeError,ValueError) as exc:
        base=record(c,arm,raw,seconds,error=str(exc))
        return [base,record(c,hybrid,raw,seconds,error=str(exc))] if formal else [base]
    statu=obj.get("status")
    base=record(c,arm,raw,seconds,statu if isinstance(statu,str) and statu in labels else None)
    if not formal:return [base]
    start=time.perf_counter()
    try:
        if task=="dung":
            rr=obj["relations"]
            if not isinstance(rr,list) or any(not isinstance(r,dict) for r in rr):
                raise ValueError("invalid relations")
            rel=[(r["id"],r["source"],r["target"]) for r in rr]
            if not c["meta"] and any(s not in c["names"] or t not in c["names"] for _,s,t in rel):
                raise ValueError("unexpected higher-order relation")
            result=dialectic(c["names"],rel,c["query"])
            result.update(relations=rel,evidence_ok=validate_provenance(c["text"],rr))
            # Quote match is a provenance check, not semantic entailment.
            q=c["query"]; label=result["prediction"]; p=result["proof"].get(q,{})
            if label=="accepted":
                why="; ".join(f"{r} from {s} is disabled because {w} is rejected" for r,s,w in p["disabled"])
                answer=f"{q} is accepted: "+(why or "there are no incoming attacks")+"."
            elif label=="rejected":answer=f"{q} is rejected: relation {p['firing'][0]} fires from accepted source {p['firing'][1]}."
            else:answer=f"{q} is undecided in the least fixed point."
        else:
            result=horn(obj)
            label=result["prediction"]; q=result["query"]
            if label in ("true","false"):
                goal=q if label=="true" else literal(opposite(atom(q)))
                trace=[]; visited=set()
                def visit(a):
                    if a in visited:return
                    visited.add(a); v=result["proof"][a]
                    for p in v.get("premises",[]):visit(p)
                    trace.append(a+" is a given fact" if v["kind"]=="fact" else
                                 a+" follows from "+", ".join(v["premises"]))
                visit(goal)
                answer=f"{q}: {label}. "+"; ".join(trace)+"."
            elif label=="unknown":
                answer=f"{q}: unknown; neither the query nor its explicit negation is derivable in the saturated program."
            else:answer="Abstention: both the query and its negation are derivable."
        result["certified_text"]=answer
        return [base,record(c,hybrid,raw,seconds+time.perf_counter()-start,**result)]
    except (KeyError,ValueError,TypeError,AttributeError) as exc:
        return [base,record(c,hybrid,raw,seconds+time.perf_counter()-start,error=str(exc))]


def dedup(rows):
    out=[]; seen=set()
    for c in rows:
        key=(" ".join(c["text"].casefold().split()),str(c["query"]).casefold())
        if key not in seen:
            seen.add(key);out.append(c)
    return out


NEW_NAMES='Zora Malik Nadia Quincy Rania Sven Talia Umar Vera Yuki Pavel Leila'.split()
NAME=re.compile(r'\b[A-Z][a-z]+\b')

STOP=set('The A An In On At After Before During According Although However Meanwhile Nevertheless Neither Both Each Every All No If When While But And Or It He She They His Her Their This That There These Those As For From With Without Since Because Instead Under Over Later Today Yesterday'.split())

def entities(text):
    return list(dict.fromkeys(m.group() for m in NAME.finditer(text) if m.group() not in STOP))
ATTACK=[
 ('attacks','attack','attacked'),('challenges','challenge','challenged'),
 ('disputes','dispute','disputed'),('criticizes','criticize','criticized'),
 ('rejects','reject','rejected'),('contradicts','contradict','contradicted'),
 ('refutes','refute','refuted'),('undermines','undermine','undermined'),
 ('questions','question','questioned'),('denounces','denounce','denounced'),
 ('rebutts','rebut','rebutted'),('discredits','discredit','discredited'),
 ('invalidates','invalidate','invalidated'),('objects to','object to','objected to'),
 ('disagrees with','disagree with','disagreed with'),('condemns','condemn','condemned'),
 ('accuses','accuse','accused'),('doubts','doubt','doubted')]

NEUTRAL=[
 ('supports','support','supported'),('admires','admire','admired'),
 ('meets','meet','met'),('sees','see','seen'),('endorses','endorse','endorsed'),
 ('accepts','accept','accepted'),('defends','defend','defended'),
 ('praises','praise','praised'),('respects','respect','respected'),
 ('trusts','trust','trusted'),('consults','consult','consulted'),
 ('welcomes','welcome','welcomed'),('helps','help','helped'),
 ('understands','understand','understood'),('encourages','encourage','encouraged'),
 ('thanks','thank','thanked'),('agrees with','agree with','agreed with'),
 ('mentions','mention','mentioned')]

NEG_ADJ=['false','wrong','unconvincing','unsupported','invalid','incorrect','unjustified','inconsistent','insufficient','unreliable']

POS_ADJ=['true','right','convincing','supported','valid','correct','justified','consistent','sufficient','reliable']

def evaluation_sets(count=32):
    # Held-out templates and lexical families. Same fixed cases for all seeds.
    r=np.random.default_rng(61387);groups={k:[] for k in ('paraphrases','lexical_ood','negation','implicit','multi_clause','coreference','old_unseen')}
    for k in range(count):
        a,b,c,d=r.choice(NEW_NAMES,4,replace=False);pos=k%2==0
        v,base,pp=(ATTACK if pos else NEUTRAL)[k%len(ATTACK)]
        edge={(a,b)} if pos else set()
        options=[f"In the debate, {a} openly {v} the position of {b}.",
                 f"The position taken by {b} has been {pp} by {a}.",
                 f"After the discussion, {a} {v} what {b} argued.",
                 f"It is {a} who {v} {b}'s reasoning."]
        groups['paraphrases'].append((options[(k//2)%4],b,edge))
        v2=(['opposes','contests','rebukes','scorns','dismisses'] if pos else ['greets','visits','commends','applauds','congratulates'])[(k//2)%5]
        groups['lexical_ood'].append((f'{a} {v2} {b}.',b,edge))
        v3=(['opposes','contests'] if pos else ['greets','visits'])[(k//2)%2]
        groups['old_unseen'].append((f'{a} {v3} {b}.',b,edge))
        # Positive and negative share attack vocabulary.
        verb=ATTACK[k%len(ATTACK)]
        if pos:s=f"{a} certainly {verb[0]} {b}'s claim."
        else:s=f"{a} did not {verb[1]} {b}'s claim."
        groups['negation'].append((s,b,edge))
        adj=r.choice(NEG_ADJ if pos else POS_ADJ)
        s=[f"In {a}'s view, the reasoning of {b} is {adj}.",
           f"{a} believes the conclusion reached by {b} to be {adj}.",
           f"The evidence offered by {b} strikes {a} as {adj}."][(k//2)%3]
        groups['implicit'].append((s,b,edge))
        if pos:
            s=f'{a} rejects {b}, while {c} refutes {a}. {d} admires {b}.';e={(a,b),(c,a)}
        else:
            s=f'{a} supports {b}, but {c} rejects {b}. {d} supports {c}.';e={(c,b)}
        groups['multi_clause'].append((s,b,e))
        s=f"{a} spoke at length. They {'reject' if pos else 'support'} {b}'s claim."
        groups['coreference'].append((s,b,edge))
    return groups

MANUAL=[
 ("Nadia finds Malik's entire case unconvincing; Pavel nevertheless supports Malik.","Malik",{("Nadia","Malik")}),
 ("Zora spoke briefly. She rejects the reasoning offered by Malik.","Malik",{("Zora","Malik")}),
 ("The report from Nadia was called inconsistent by Pavel.","Nadia",{("Pavel","Nadia")}),
 ("Malik did not reject Nadia's proposal, although Pavel rejected it.","Nadia",{("Pavel","Nadia")}),
 ("Quincy thinks the evidence presented by Vera is insufficient.","Vera",{("Quincy","Vera")}),
 ("Umar disputes Rania's conclusion. Vera contradicts Umar's conclusion.","Rania",{("Umar","Rania"),("Vera","Umar")}),
 ("Talia and Vera met for coffee. Neither attacked the other.","Vera",set()),
 ("Sven challenges Umar's claim but does not criticize Vera.","Vera",{("Sven","Umar")}),
 ("Rania accepts what Malik argued, whereas Vera rejects what Malik argued.","Malik",{("Vera","Malik")}),
 ("Nadia would challenge Malik if new facts came to light.","Malik",set()),
 ("The reasoning of Pavel is sound, according to Zora.","Pavel",set()),
 ("The reasoning of Pavel is flawed, according to Zora.","Pavel",{("Zora","Pavel")}),
 ("Leila questioned Vera's claim, and Yuki later rebutted Leila's claim.","Vera",{("Leila","Vera"),("Yuki","Leila")}),
 ("Vera welcomed Talia. Talia thanked Vera.","Talia",set()),
 ("Malik's evidence fails to convince Nadia.","Malik",{("Nadia","Malik")}),
 ("Rania's conclusion cannot be accepted, maintains Sven.","Rania",{("Sven","Rania")}),
 ("Quincy clearly agrees with Yuki's interpretation.","Yuki",set()),
 ("Pavel alleges that Sven's conclusion is unsupported.","Sven",{("Pavel","Sven")}),
 ("Nadia opposes Malik's position. Malik contests Nadia's position.","Malik",{("Nadia","Malik"),("Malik","Nadia")}),
 ("Vera does not oppose Talia's position.","Talia",set()),
 ("Yuki spoke. They defend Leila's proposal.","Leila",set()),
 ("Umar's argument is dismissed by Pavel.","Umar",{("Pavel","Umar")}),
 ("Malik was congratulated by Nadia after the meeting.","Malik",set()),
 ("Sven rejects the argument of Zora; Zora rejects the argument of Sven.","Sven",{("Sven","Zora"),("Zora","Sven")}),
]

CONFIRM=[
 ("Daria emphatically refutes the case made by Omar.","Omar",{("Daria","Omar")}),
 ("Omar's explanation was challenged in public by Daria.","Omar",{("Daria","Omar")}),
 ("Boris has never challenged the reasoning of Selma.","Selma",set()),
 ("Selma criticizes the claim submitted by Boris; Daria contradicts Selma.","Boris",{("Selma","Boris"),("Daria","Selma")}),
 ("Imane met Omar yesterday. Selma welcomed Daria.","Daria",set()),
 ("Boris spoke. He disputes the argument presented by Selma.","Selma",{("Boris","Selma")}),
 ("Selma spoke. She supports the evidence presented by Boris.","Boris",set()),
 ("Daria spoke. They contradict the reasoning offered by Omar.","Omar",{("Daria","Omar")}),
 ("Omar maintains that the argument advanced by Imane is wrong.","Imane",{("Omar","Imane")}),
 ("Imane judges the evidence supplied by Daria to be sufficient.","Daria",set()),
 ("Boris calls Selma's reasoning incorrect.","Selma",{("Boris","Selma")}),
 ("The claim submitted by Omar is not convincing to Daria.","Omar",{("Daria","Omar")}),
 ("Selma rebukes Boris.","Boris",{("Selma","Boris")}),
 ("Daria commends Omar.","Omar",set()),
 ("Imane scorns Boris.","Boris",{("Imane","Boris")}),
 ("Omar applauds Selma.","Selma",set()),
 ("Selma opposes Daria. Daria opposes Selma.","Daria",{("Selma","Daria"),("Daria","Selma")}),
 ("Boris contests Omar's position, but Imane contests Boris's position.","Omar",{("Boris","Omar"),("Imane","Boris")}),
 ("Daria respects Selma, whereas Omar condemns Selma.","Selma",{("Omar","Selma")}),
 ("Imane does not question the proposal made by Boris.","Boris",set()),
 ("Omar might contradict Daria tomorrow.","Daria",set()),
 ("Boris considers the evidence provided by Imane reliable.","Imane",set()),
 ("Selma declares the reasoning presented by Omar invalid.","Omar",{("Selma","Omar")}),
 ("Imane is thanked by Daria.","Imane",set()),
]


import random
def regression_cases(quick=False):
    out=[]
    for i,item in enumerate(ORIGINAL):
        text,q,edges,group=item
        names=list(dict.fromkeys(entities(text)+[q]))
        # Références indépendantes des prédictions : arêtes annotées.
        assert all(x in names for e in edges for x in e), item
        gold=ground_labels(names,edges)[q]
        out.append({'id':f'a6-{i:03}', 'text':text,'query':q,'names':names,'gold_edges':edges,'gold':gold,'group':group})
    rng=random.Random(SEED)
    rng.shuffle(out)
    out=out[:12 if quick else MAX_ANCHOR]
    bank=['Adele','Bruno','Camille','Dorian','Elsa','Felix','Gisele','Hector','Iris','Jules','Klara','Lucien']
    for n in range(0 if quick else NEW_GRAPHS):
        names=rng.sample(bank,rng.randint(3,8)); k=len(names)
        typ=n%4
        if typ==0: edges=[(names[i+1],names[i]) for i in range(k-1)]
        elif typ==1: edges=[(names[i],names[(i+1)%k]) for i in range(k)]
        elif typ==2: edges=[(a,b) for a in names for b in names if a!=b and rng.random()<.21]
        else: edges=[(names[0],names[1]),(names[1],names[0]),(names[2],names[0])]
        phrases=[]
        for a,b in edges:
            phrases.append(rng.choice([f"{a} explicitly rejects the claim of {b}.", f"The claim advanced by {b} is disputed by {a}.", f"{a} considers {b}'s argument invalid."]))
        phrases.extend(f'{a} attends the debate.' for a in names)
        rng.shuffle(phrases);text=' '.join(phrases); q=names[0]
        gold=ground_labels(names,edges)[q]
        out.append({'id':f'new-{n:03}','text':text,'query':q,'names':names,'gold_edges':sorted(map(list,set(edges))),'gold':gold,'group':['chain','cycle','random','defended_cycle'][typ]})
    return out


MAX_ANCHOR=272
NEW_GRAPHS=64
ORIGINAL = [(str(t),str(q),sorted([list(map(str,p)) for p in e]),group)
            for group,rows in {**evaluation_sets(),'manual':MANUAL,'confirmation':CONFIRM}.items()
            for t,q,e in rows]


def build_dung_cases(quick=False):
    regression=[]
    for c in regression_cases(quick):
        c.update(split="regression",meta=False,
                 gold_relations=[(f"r{k+1}",*e) for k,e in enumerate(c.pop("gold_edges"))])
        regression.append(c)
    fresh=[]
    for seed in HOLDOUT_SEEDS:
        for c in fresh_cases(seed,6 if quick else 48,6 if quick else 24):
            c["id"]=f"{seed}-{c['id']}"; c["split"]=f"holdout-{seed}";fresh.append(c)
    cases=dedup(regression+fresh)
    assert len({c["id"] for c in cases})==len(cases)
    return cases


REGRESSION_KEYS=[('AttNoneg-OWA-D5-1349', 'Dave is not rough.'), ('RelNoneg-OWA-D3-1129', 'The rabbit is not round.'), ('RelNoneg-OWA-D1-1923', 'The squirrel eats the lion.'), ('RelNoneg-OWA-D1-1861', 'The bear is cold.'), ('AttNeg-OWA-D0-2799', 'Dave is not cold.'), ('AttNoneg-OWA-D0-2562', 'Anne is smart.'), ('AttNonegNatLang-OWA-304', 'Charlie is green.'), ('AttNoneg-OWA-D0-1548', 'Fiona is quiet.'), ('AttNoneg-OWA-D3-334', 'Fiona is green.'), ('AttNeg-OWA-D3-56', 'Erin is not white.'), ('AttNonegNatLang-OWA-269', 'Fred is rough.'), ('AttNeg-OWA-D1-2078', 'Erin is not cold.'), ('RelNeg-OWA-D3-82', 'The bear is big.'), ('AttNeg-OWA-D1-354', 'Fiona is red.'), ('RelNoneg-OWA-D0-766', 'The tiger does not chase the rabbit.'), ('RelNeg-OWA-D0-5686', 'The tiger does not visit the tiger.'), ('RelNeg-OWA-D0-3763', 'The lion sees the lion.'), ('AttNoneg-OWA-D5-54', 'Harry is young.'), ('RelNeg-OWA-D3-1022', 'The cow is red.'), ('AttNoneg-OWA-D3-1244', 'Dave is not kind.'), ('AttNoneg-OWA-D3-978', 'Harry is not red.'), ('RelNeg-OWA-D0-1499', 'The mouse is not young.'), ('RelNeg-OWA-D3-1558', 'The cow is not red.'), ('RelNoneg-OWA-D5-892', 'The bald eagle does not visit the bald eagle.'), ('AttNeg-OWA-D1-2764', 'Charlie is not nice.'), ('RelNoneg-OWA-D1-2609', 'The cat does not visit the bear.'), ('RelNoneg-OWA-D3-1133', 'The bear likes the dog.'), ('RelNoneg-OWA-D3-1210', 'The lion does not eat the lion.'), ('AttNeg-OWA-D0-694', 'Charlie is not furry.'), ('AttNeg-OWA-D5-461', 'Anne is red.'), ('RelNoneg-OWA-D2-331', 'The dog sees the dog.'), ('RelNeg-OWA-D2-665', 'The squirrel is not young.'), ('AttNoneg-OWA-D2-1855', 'Harry is rough.'), ('AttNoneg-OWA-D5-831', 'Dave is not young.'), ('RelNoneg-OWA-D1-1108', 'The bear is kind.'), ('AttPos-OWA-ElectricityRB4-17', 'The current does not run through the circuit.'), ('AttNoneg-OWA-D0-5142', 'Anne is kind.'), ('AttNoneg-OWA-D3-596', 'Erin is smart.'), ('AttNoneg-OWA-D3-1567', 'Gary is quiet.'), ('RelNeg-OWA-D3-855', 'The squirrel does not visit the squirrel.'), ('AttNoneg-OWA-D1-2410', 'Dave is not nice.'), ('RelNoneg-OWA-D3-520', 'The dog does not like the cat.'), ('AttNoneg-OWA-D0-5021', 'Fiona is not rough.'), ('AttNeg-OWA-D2-849', 'Harry is not quiet.'), ('AttNeg-OWA-D0-1038', 'Bob is not kind.'), ('AttNonegNatLang-OWA-41', 'Dave is not rough.'), ('AttNoneg-OWA-D3-1301', 'Charlie is not big.'), ('AttNeg-OWA-D2-648', 'Erin is round.'), ('RelNeg-OWA-D2-375', 'The tiger is not big.'), ('AttNeg-OWA-D0-384', 'Harry is not young.'), ('RelNeg-OWA-D1-843', 'The bear is red.'), ('RelNeg-OWA-D3-870', 'The mouse eats the lion.'), ('RelNeg-OWA-D1-2264', 'The cat is young.'), ('AttNoneg-OWA-D3-334', 'Charlie is round.'), ('AttNoneg-OWA-D2-1573', 'Anne is quiet.'), ('RelNeg-OWA-D1-207', 'The cow visits the bald eagle.'), ('RelNeg-OWA-D3-1480', 'The mouse is red.'), ('AttPos-OWA-ElectricityRB4-95', 'The circuit includes the light bulb.'), ('RelNoneg-OWA-D5-938', 'The bald eagle sees the squirrel.'), ('RelNeg-OWA-D2-10', 'The squirrel is nice.')]

def proof_cases(quick=False, n_new=120):
    from datasets import load_dataset
    ds=load_dataset("tasksource/proofwriter",split="test")
    wanted={tuple(x):i for i,x in enumerate(REGRESSION_KEYS)}
    reg={}
    def make(row,ident,split):
        return dict(id=ident,source_id=str(row["id"]),group="ProofWriter-OWA",split=split,
                    text=row["theory"],query=row["question"],gold=str(row["answer"]).lower(),
                    depth=row.get("QDep"))
    for row in ds:
        key=(str(row["id"]),row["question"])
        if key in wanted:reg[wanted[key]]=make(row,f"pw-old-{wanted[key]:03}","regression")
        if len(reg)==len(wanted):break
    if len(reg)!=len(wanted):
        raise RuntimeError(f"ProofWriter regression manifest changed: {len(reg)}/{len(wanted)}")
    rows=[reg[k] for k in sorted(reg)]
    seen={" ".join(c["text"].split()).casefold() for c in rows}
    n=6 if quick else n_new
    quota={s:n//3+(i<n%3) for i,s in enumerate(HORN)}
    for row in ds.shuffle(seed=HOLDOUT_SEEDS[0]):
        label=str(row["answer"]).lower()
        key=" ".join(row["theory"].split()).casefold()
        if "OWA" not in str(row["id"]).upper() or not quota.get(label,0) or key in seen:continue
        rows.append(make(row,f"pw-new-{n-sum(quota.values()):03}","holdout"))
        seen.add(key);quota[label]-=1
        if not sum(quota.values()):break
    if sum(quota.values()):raise RuntimeError("Insufficient distinct ProofWriter holdout theories")
    return dedup(([reg[k] for k in sorted(reg)][:6] if quick else list(reg.values()))+[c for c in rows if c["split"]=="holdout"])


def summarize(rows):
    out=[]
    for arm in sorted({r["arm"] for r in rows}):
        rr=[r for r in rows if r["arm"]==arm];n=len(rr)
        ok=sum(r["valid"] and r["prediction"]==r["gold"] for r in rr)
        v=sum(r["valid"] for r in rr)
        out.append(dict(arm=arm,n=n,correct=ok,accuracy=ok/n,coverage=v/n,
                        conditional_accuracy=ok/v if v else None,
                        verified=sum(r.get("verified",False) for r in rr),
                        mean_seconds=float(np.mean([r["seconds"] for r in rr]))))
    return out
def paired(rows,hybrid,baseline):
    lookup=lambda arm:{r["id"]:int(r["valid"] and r["prediction"]==r["gold"]) for r in rows if r["arm"]==arm}
    a,b=lookup(baseline),lookup(hybrid);assert a.keys()==b.keys()
    delta=np.array([b[k]-a[k] for k in sorted(a)])
    w,l=int((delta==1).sum()),int((delta==-1).sum())
    bs=np.random.default_rng(SEED).choice(delta,(2000,len(delta)),replace=True).mean(1)
    return dict(baseline=baseline,hybrid=hybrid,n=len(delta),gain_pp=float(100*delta.mean()),
                ci95_pp=(100*np.percentile(bs,[2.5,97.5])).tolist(),wins=w,losses=l,
                mcnemar_p=float(binomtest(w,w+l,.5).pvalue) if w+l else 1.)
def report_task(rows,hybrid):
    out={}
    partitions={"all":rows,**{s:[r for r in rows if r["split"]==s] for s in sorted({r["split"] for r in rows})}}
    for s,rr in partitions.items():
        baselines=sorted({r["arm"] for r in rr if r["arm"]!=hybrid})
        out[s]={"metrics":summarize(rr),"paired":[paired(rr,hybrid,b) for b in baselines]}
    out["by_group"]={g:summarize([r for r in rows if r["group"]==g]) for g in sorted({r["group"] for r in rows})}
    return out
def graph_metrics(rows,cases):
    gold={c["id"]:c for c in cases};tp=fp=fn=exact=valid=span=0
    for r in rows:
        c=gold[r["id"]]
        key=lambda x:tuple(x) if c["meta"] else tuple(x[1:])
        g={key(x) for x in c["gold_relations"]};p={key(x) for x in r.get("relations",[])}
        valid+=int("relations" in r);span+=int(r.get("evidence_ok",False))
        tp+=len(g&p);fp+=len(p-g);fn+=len(g-p)
        exact+=int("relations" in r and g==p)
    n=len(rows)
    return dict(n=n,f1=2*tp/max(1,2*tp+fp+fn),exact_graph=exact/n,graph_coverage=valid/n,
                quote_coverage=span/n,tp=tp,fp=fp,fn=fn)


def load_curator(path=DEFAULT_AGENT_PATH):
    """Charge l'agent existant sans lancer son protocole physiologique."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Agent graph_curator introuvable : {path} (--agent-path)")
    spec = importlib.util.spec_from_file_location('kairos_graph_curator', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, 'gemini', None)):
        raise ValueError(f"L'agent {path} ne fournit pas gemini(model, consigne, contenu, schema).")
    return module


def gemini_schema(value):
    """Le response_schema du curateur refuse additionalProperties (HTTP 400)."""
    if isinstance(value, list):
        return [gemini_schema(item) for item in value]
    if isinstance(value, dict):
        return {key: gemini_schema(item) for key, item in value.items()
                if key != 'additionalProperties'}
    return value


class GeminiAgent:
    """Réutilise gemini() et la clé de graph_curator ; aucun fournisseur de repli."""

    def __init__(self, model=DEFAULT_MODEL, agent_path=DEFAULT_AGENT_PATH,
                 key_file=None, request_interval=7.0):
        self.agent = load_curator(agent_path)
        self.agent.MOCK = False
        if key_file is not None:
            self.agent.KEY_FILE = Path(key_file).expanduser()
        self.key_file = getattr(self.agent, 'KEY_FILE', None)
        self.arm_prefix = 'Gemini'
        self.provider = 'gemini'
        self.temperature = 0.5
        self.model = model
        self.request_interval = request_interval
        self._last_request = None

    def _request(self, text, schema_key):
        return self.agent.gemini(
            self.model,
            "Solve the supplied reasoning task. Return only the requested JSON object. "
            "Do not add information that is absent from the prompt.",
            {"prompt": text}, gemini_schema(SCHEMAS[schema_key]))

    def generate(self, text, schema_key):
        if self._last_request is not None:
            delay = self.request_interval - (time.monotonic() - self._last_request)
            if delay > 0:
                time.sleep(delay)
        start = time.perf_counter()
        self._last_request = time.monotonic()
        result = self._request(text, schema_key)
        elapsed = time.perf_counter() - start
        # graph_curator renvoie [] lorsque ses tentatives API sont épuisées.
        # Arrêter permet de reprendre ce cas, sans enregistrer une fausse prédiction.
        if not isinstance(result, dict):
            raise RuntimeError(f"{self.arm_prefix} n'a pas renvoyé d'objet JSON ; vérifier clé, modèle et quota. "
                               "Les prédictions déjà enregistrées sont conservées.")
        return json.dumps(result, ensure_ascii=False), elapsed


class NvidiaAgent(GeminiAgent):
    """Réutilise nvidia() du curateur et son contrat de liste de réponses."""

    def __init__(self, model=DEFAULT_NVIDIA_MODEL, agent_path=DEFAULT_AGENT_PATH,
                 key_file=None, request_interval=7.0):
        super().__init__(model, agent_path, request_interval=request_interval)
        if not callable(getattr(self.agent, 'nvidia', None)):
            raise ValueError("L'agent graph_curator ne fournit pas nvidia().")
        if key_file is not None:
            self.agent.NVIDIA_KEY_FILE = Path(key_file).expanduser()
        self.key_file = self.agent.NVIDIA_KEY_FILE
        self.arm_prefix = 'Kimi' if 'kimi' in model.lower() else 'NVIDIA'
        self.provider = 'nvidia'
        self.temperature = 1.0

    def _request(self, text, schema_key):
        schema = {'type': 'array', 'items': SCHEMAS[schema_key],
                  'minItems': 1, 'maxItems': 1}
        results = self.agent.nvidia(
            self.model,
            "Solve the supplied reasoning task. Return exactly one answer object as "
            "the sole item of resultats. Use only information from the prompt.",
            {'prompt': text}, schema)
        if not isinstance(results, list) or len(results) != 1 or not isinstance(results[0], dict):
            raise RuntimeError('NVIDIA doit renvoyer exactement un objet de réponse dans resultats.')
        return results[0]


def run_task(cases, task, run_dir, client):
    """Deux appels par cas ; le solveur utilise le JSON du bras formalisé."""
    path = Path(run_dir) / f"{task}_predictions.jsonl"
    lookup = {}
    expected_ids = {c['id'] for c in cases}
    arm_prefix = getattr(client, 'arm_prefix', 'Gemini')
    direct_arm, formal_arm = arm_prefix + '_direct', arm_prefix + '_formal'
    hybrid = "KAIROS_reified" if task == "dung" else "KAIROS_Horn"
    expected_arms = {direct_arm, formal_arm, hybrid}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                row = json.loads(line)
                key = (row['id'], row['arm'])
                if key[0] in expected_ids and key[1] in expected_arms:
                    lookup[key] = row
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
        if path.stat().st_size:
            with path.open('rb+') as handle:
                handle.seek(-1, 2)
                if handle.read() != b'\n':
                    handle.write(b'\n')
    for formal in (False, True):
        arms = [formal_arm, hybrid] if formal else [direct_arm]
        todo = [c for c in cases if not all((c['id'], a) in lookup for a in arms)]
        schema_key = task + ('_formal' if formal else '_direct')
        for i, case in enumerate(todo, 1):
            print(f"[{schema_key}] {i}/{len(todo)} {case['id']}", flush=True)
            if formal and (case['id'], formal_arm) in lookup:
                # Coupure entre l'écriture du statut et celle du certificat :
                # réutiliser la formalisation sauvegardée, sans nouvel appel API.
                saved = lookup[(case['id'], formal_arm)]
                raw, seconds = saved['raw'], saved['seconds']
            else:
                raw, seconds = client.generate(prompt(case, task, formal), schema_key)
            with path.open('a', encoding='utf-8') as handle:
                for row in decode(case, task, formal, raw, seconds, arm_prefix):
                    lookup[(row['id'], row['arm'])] = row
                    handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                    handle.flush()
    rows = list(lookup.values())
    assert len(rows) == 3 * len(cases)
    return rows


def write_report(dung_rows, horn_rows, cases, proofwriter_cases, run_dir, plot=True):
    run_dir = Path(run_dir)
    report = {"dung": report_task(dung_rows, "KAIROS_reified")}
    if horn_rows:
        report["proofwriter"] = report_task(horn_rows, "KAIROS_Horn")
    graph_rows = [r for r in dung_rows if r['arm'] == 'KAIROS_reified']
    report['graph'] = {
        s: graph_metrics([r for r in graph_rows if s == 'all' or r['split'] == s], cases)
        for s in ['all'] + sorted({r['split'] for r in graph_rows})}
    report['horn_errors'] = dict(Counter(
        r.get('error', 'inconsistent query') for r in horn_rows
        if r['arm'] == 'KAIROS_Horn' and not r['valid']))
    for name, obj in [('summary', report), ('dung_cases', cases),
                      ('proofwriter_cases', proofwriter_cases)]:
        (run_dir / f'{name}.json').write_text(
            json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    pd.DataFrame(dung_rows + horn_rows).to_csv(run_dir / 'predictions.csv', index=False)
    frames = []
    for task in ('dung', 'proofwriter'):
        if task not in report:
            continue
        for split, part in report[task].items():
            if split == 'by_group':
                continue
            frame = pd.DataFrame(part['metrics']).assign(task=task, split=split)
            frames.append(frame)
            print(f'\n{task} / {split}')
            print(frame.to_string(index=False))
            print(pd.DataFrame(part['paired']).to_string(index=False))
    if plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        frame = pd.concat(frames, ignore_index=True)
        frame = frame[frame.split == 'all'].copy()
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.bar(frame.task + ' / ' + frame.arm, 100 * frame.accuracy)
        ax.set_ylim(0, 100)
        ax.set_ylabel('Accuracy (%)')
        plt.xticks(rotation=25, ha='right')
        fig.tight_layout()
        fig.savefig(run_dir / 'accuracy.png', dpi=150)
        plt.close(fig)
    for row in [r for r in dung_rows + horn_rows if r.get('certified_text')][:5]:
        print(row['certified_text'])
    archive = shutil.make_archive(str(run_dir.parent / (run_dir.name + '_results')), 'zip', run_dir)
    print(f'\nRésultats : {run_dir}\nArchive : {archive}')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--self-test', action='store_true', help='Autotests CPU, sans clé ni réseau.')
    parser.add_argument('--quick', action='store_true', help='Corpus réduit du notebook.')
    parser.add_argument('--limit', type=int, help='Limiter chaque tâche à N cas (test de fonctionnement).')
    parser.add_argument('--no-proofwriter', action='store_true', help='Désactiver le corpus Hugging Face.')
    parser.add_argument('--new-proof-cases', type=int, default=120)
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--provider', choices=('gemini', 'nvidia'), default='gemini')
    parser.add_argument('--model', help='Défaut : Gemini Flash-Lite ou NVIDIA Nemotron Super VL selon le fournisseur.')
    parser.add_argument('--agent-path', type=Path, default=DEFAULT_AGENT_PATH)
    parser.add_argument('--key-file', type=Path, help='Défaut : celui de graph_curator.')
    parser.add_argument('--request-interval', type=float, default=7.0, help='Secondes minimum entre appels (défaut 7).')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    args.model = args.model or (DEFAULT_NVIDIA_MODEL if args.provider == 'nvidia' else DEFAULT_MODEL)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(Anchor8Tests)
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if args.limit is not None and args.limit < 1:
        parser.error('--limit doit être positif.')
    if args.new_proof_cases < 0 or args.request_interval < 0:
        parser.error('--new-proof-cases et --request-interval doivent être positifs ou nuls.')
    if args.provider == 'gemini' and not args.model.startswith('gemini-'):
        parser.error('--model doit désigner un modèle Gemini.')
    if args.provider == 'nvidia' and (args.model.startswith('gemini-') or '/' not in args.model):
        parser.error('--model doit désigner un modèle NVIDIA sous la forme organisation/modèle.')
    random.seed(SEED)
    np.random.seed(SEED)
    client_class = NvidiaAgent if args.provider == 'nvidia' else GeminiAgent
    client = client_class(args.model, args.agent_path, args.key_file, args.request_interval)
    if not client.key_file.is_file() or not client.key_file.read_text(encoding='utf-8').strip():
        parser.error(f'Clé {args.provider} absente ou vide ; renseigner {client.key_file} ou --key-file.')
    try:
        if args.provider == 'gemini':
            from google import genai  # noqa: F401 : vérifier avant tout téléchargement
        cases = build_dung_cases(args.quick)
        proofwriter_cases = [] if args.no_proofwriter else proof_cases(args.quick, args.new_proof_cases)
    except ImportError as exc:
        parser.error(f'Dépendance manquante ({exc.name}) : installer requirements-kairos.txt.')
    if args.limit is not None:
        cases, proofwriter_cases = cases[:args.limit], proofwriter_cases[:args.limit]
    print('Dung :', len(cases), Counter(c['split'] for c in cases))
    print('ProofWriter :', len(proofwriter_cases), Counter(c['split'] for c in proofwriter_cases))
    config = {
        'version': 'anchor8-api', 'provider': args.provider, 'model': args.model,
        'agent_path': str(args.agent_path.expanduser().resolve()),
        'agent_sha256': hashlib.sha256(args.agent_path.expanduser().read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'seed': SEED, 'holdout_seeds': HOLDOUT_SEEDS, 'quick': args.quick,
        'limit': args.limit, 'new_proof_cases': args.new_proof_cases,
        'json_schema_requested': True, 'decode': 'graph_curator.' + args.provider,
        'temperature': client.temperature, 'request_interval': args.request_interval,
        'dataset_hash': hashlib.sha256(json.dumps(cases + proofwriter_cases, sort_keys=True).encode()).hexdigest()}
    tag = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    run_dir = args.out.expanduser() / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'run_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    # Conserver les corpus même si le quota interrompt le benchmark.
    for name, corpus in [('dung_cases', cases), ('proofwriter_cases', proofwriter_cases)]:
        (run_dir / f'{name}.json').write_text(json.dumps(corpus, indent=2), encoding='utf-8')
    print(f'Agent : {args.agent_path}\n{args.provider} : {args.model}\nRésultats : {run_dir}', flush=True)
    dung_rows = run_task(cases, 'dung', run_dir, client)
    horn_rows = run_task(proofwriter_cases, 'horn', run_dir, client) if proofwriter_cases else []
    write_report(dung_rows, horn_rows, cases, proofwriter_cases, run_dir, plot=not args.no_plot)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (RuntimeError, FileNotFoundError) as exc:
        print(f'Erreur : {exc}', file=sys.stderr)
        raise SystemExit(1)
