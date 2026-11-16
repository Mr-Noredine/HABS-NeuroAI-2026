import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import process as p


class ContextConflictTests(unittest.TestCase):
    def require(self):
        self.assertTrue(callable(getattr(p, 'cf_learn_contexts', None)), 'Contextual conflict learning is not implemented')

    def example(self, prefix, count=6):
        rows=[]
        for person in range(count):
            for value in [-1., 1.]:
                for repeat in range(8):
                    rows.append(dict(participant=f'{prefix}{person}',day='1',marker=len(rows),video='toy',
                                     label='joy' if value > 0 else 'fear', signal=1., context=value))
        catalog={'schema_version':1,'features':['signal','context'],'predicates':{
            'signal':{'field':'signal','op':'gt','value':0.},
            'up':{'field':'context','op':'gt','value':0.},
            'down':{'field':'context','op':'lte','value':0.}},
            'missing_policy':'neither_gt_nor_lte_asserted'}
        theory={'rules':[{'id':'j','conclusion':'joy','conditions':['signal']},
                         {'id':'f','conclusion':'fear','conditions':['signal']}],
                'exceptions':[],'preferences':[]}
        return rows,catalog,theory

    def test_contextual_preferences_resolve_opposite_contexts(self):
        self.require()
        train,cat,theory=self.example('d')
        val,_,_=self.example('v')
        learned=p.cf_learn_contexts(theory,cat,train,val)
        self.assertGreater(len(learned['theory']['preferences']),0)
        self.assertGreater(len(learned['theory']['exceptions']),0)
        graph=p.nf_compile(learned['theory'],cat)
        self.assertEqual(p.nf_infer(graph,cat,{'signal':1.,'context':1.})['decision'],'joy')
        self.assertEqual(p.nf_infer(graph,cat,{'signal':1.,'context':-1.})['decision'],'fear')
        self.assertGreater(len(learned['provenance']),0)
        # The ordinary graph is genuinely undecided before learning.
        base=p.nf_compile(theory,cat)
        self.assertEqual(p.nf_infer(base,cat,{'signal':1.,'context':1.})['decision'],'ABSTAIN')

    def test_validation_cannot_choose_an_alternative_candidate(self):
        self.require()
        train,cat,theory=self.example('d')
        val,_,_=self.example('v')
        a=p.cf_learn_contexts(theory,cat,train,val)
        for row in val: row['label']='neutral'
        b=p.cf_learn_contexts(theory,cat,train,val)
        self.assertEqual(a['candidates'],b['candidates'])
        self.assertEqual(b['theory']['preferences'],[])
        self.assertEqual(b['theory']['exceptions'],[])

    def test_same_subjects_are_rejected(self):
        self.require()
        train,cat,theory=self.example('d')
        with self.assertRaisesRegex(ValueError,'disjoints'):
            p.cf_learn_contexts(theory,cat,train,train)

    def test_missing_context_does_not_force_a_winner(self):
        self.require()
        train,cat,theory=self.example('d');val,_,_=self.example('v')
        learned=p.cf_learn_contexts(theory,cat,train,val)
        graph=p.nf_compile(learned['theory'],cat)
        self.assertEqual(p.nf_infer(graph,cat,{'signal':1.,'context':float('nan')})['decision'],'ABSTAIN')

    def test_exception_to_exception_restores_rule(self):
        self.require()
        _,cat,theory=self.example('d')
        theory['rules']=theory['rules'][:1]
        theory['exceptions']=[{'id':'bad','conditions':['down'],'target_kind':'rule','target':'j'},
                              {'id':'rescue','conditions':['up'],'target_kind':'exception','target':'bad'}]
        cat=copy.deepcopy(cat)
        cat['predicates']['up']={'field':'signal','op':'gt','value':2.}
        graph=p.nf_compile(theory,cat)
        self.assertEqual(p.nf_infer(graph,cat,{'signal':1.,'context':-1.})['decision'],'ABSTAIN')
        self.assertEqual(p.nf_infer(graph,cat,{'signal':3.,'context':-1.})['decision'],'joy')

    def test_input_theory_is_not_mutated_and_bundle_reloads(self):
        self.require()
        train,cat,theory=self.example('d');val,_,_=self.example('v')
        before=copy.deepcopy(theory)
        learned=p.cf_learn_contexts(theory,cat,train,val)
        self.assertEqual(theory,before)
        with tempfile.TemporaryDirectory() as tmp:
            graph=p.nf_compile(learned['theory'],cat)
            p.nf_save(Path(tmp),graph,cat,{'contexts':learned['provenance']},{})
            bundle=p.nf_load(Path(tmp))
            self.assertEqual(p.nf_infer(bundle['graph'],bundle['catalog'],{'signal':1.,'context':1.})['decision'],'joy')

    def test_both_rules_wrong_are_not_preference_supervision(self):
        self.require()
        train,cat,theory=self.example('d');val,_,_=self.example('v')
        for row in train+val: row['label']='neutral'
        learned=p.cf_learn_contexts(theory,cat,train,val)
        self.assertEqual(learned['theory']['preferences'],[])
        self.assertFalse(any(c['kind']=='preference' for c in learned['candidates']))

    def test_learns_three_levels_of_exceptions_from_experience(self):
        self.require()
        def rows(prefix):
            out=[]
            for person in range(4):
                for e in (0,1):
                    for m in (0,1):
                        for n in (0,1):
                            for repeat in range((2 if m else 8)*(2 if n else 8)):
                                good=not(e and not(m and not n))
                                out.append(dict(participant=f'{prefix}{person}',day='1',marker=len(out),video='toy',
                                                signal=1.,e=float(e),m=float(m),n=float(n),label='joy' if good else 'fear'))
            return out
        cat={'schema_version':1,'features':['signal','e','m','n'],'predicates':{
            f:{'field':f,'op':'gt','value':.5} for f in ['signal','e','m','n']}}
        theory={'rules':[{'id':'r','conclusion':'joy','conditions':['signal']}], 'exceptions':[], 'preferences':[]}
        learned=p.cf_learn_contexts(theory,cat,rows('d'),rows('v'))
        self.assertEqual(len(learned['theory']['exceptions']),3)
        graph=p.nf_compile(learned['theory'],cat)
        for n,expected in [(0.,'joy'),(1.,'ABSTAIN')]:
            self.assertEqual(p.nf_infer(graph,cat,dict(signal=1.,e=1.,m=1.,n=n))['decision'],expected)

    def test_participant_bootstrap_is_paired_and_reproducible(self):
        self.assertTrue(callable(getattr(p, 'cf_uncertainty', None)), 'Participant intervals are not implemented')
        records=[dict(participant=f'P{i//3}',label='joy',base='ABSTAIN',contextual='joy',ridge='joy') for i in range(12)]
        a=p.cf_uncertainty(records,replicates=40)
        self.assertEqual(a,p.cf_uncertainty(records,replicates=40))
        self.assertEqual(a['resampling_unit'],'participant')
        self.assertEqual(a['participants'],4)
        self.assertEqual(a['comparisons']['contextual_minus_base']['coverage_delta_ci95'],[1.,1.])
        self.assertEqual(a['comparisons']['contextual_minus_ridge']['macro_f1_delta_ci95'],[0.,0.])

    def test_original_eeg_quality_channels_are_available_for_exceptions(self):
        row={f'quality__{name}':0. for name in ('raw','clean','spatial','ecg','gsr','resp')}
        row.update(label='joy',participant='P1',rating_valence=8.,quality__invented=1.)
        self.assertEqual(p.nf_features([row]),sorted(f'quality__{name}' for name in ('raw','clean','spatial','ecg','gsr','resp')))

    def test_learned_score_order_resolves_conflict_and_reports_its_policy(self):
        self.assertTrue(callable(getattr(p,'cf_ranked_decide',None)), 'Learned score ordering is missing')
        _,cat,theory=self.example('d')
        probabilities=np.full(12,.01); probabilities[p.EMOTIONS.index('joy')]=.8
        probabilities/=probabilities.sum()
        result=p.cf_ranked_decide(theory,cat,{'signal':1.,'context':1.},probabilities)
        self.assertEqual(result['decision'],'joy')
        self.assertEqual(result['policy'],'MODEL_SCORE_ORDER_NOT_INDEPENDENT_PHYSIOLOGICAL_PROOF')
        self.assertGreater(len(result['instantiated_preferences']),0)

    def test_learned_score_order_preserves_missing_evidence_and_exact_ties(self):
        self.assertTrue(callable(getattr(p,'cf_ranked_decide',None)))
        _,cat,theory=self.example('d')
        equal=np.ones(12)/12
        self.assertEqual(p.cf_ranked_decide(theory,cat,{'signal':1.,'context':1.},equal)['reason'],'unresolved_conflict')
        scored=equal.copy();scored[p.EMOTIONS.index('joy')]+=.1;scored/=scored.sum()
        self.assertEqual(p.cf_ranked_decide(theory,cat,{'context':1.},scored)['reason'],'insufficient_evidence')

    def test_learned_order_cannot_revive_a_rule_defeated_by_exception(self):
        self.assertTrue(callable(getattr(p,'cf_ranked_decide',None)))
        _,cat,theory=self.example('d')
        theory['exceptions']=[{'id':'badj','conditions':['up'],'target_kind':'rule','target':'j'}]
        probs=np.full(12,.01);probs[p.EMOTIONS.index('joy')]=.8;probs/=probs.sum()
        result=p.cf_ranked_decide(theory,cat,{'signal':1.,'context':1.},probs)
        self.assertEqual(result['decision'],'fear')

    def test_ridge_score_class_order_must_match_emotion_order(self):
        with self.assertRaisesRegex(ValueError,'ordre'):
            p.cf_ridge_probability({'class_order':list(reversed(p.EMOTIONS))},[{}])

    def test_reference_fold_map_rejects_another_experiment(self):
        self.assertTrue(callable(getattr(p,'cf_validate_reference',None)), 'Reference fold guard is missing')
        records=[dict(trial_id='a',participant='P1',fold=0),dict(trial_id='b',participant='P2',fold=1)]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'subjects').mkdir()
            p.pd.DataFrame([dict(records[0],fold=1),dict(records[1],fold=0)]).to_csv(root/'subjects/predictions.tsv',sep='\t',index=False)
            with self.assertRaisesRegex(ValueError,'plis'):
                p.cf_validate_reference(root,records)

    def test_ranked_intervals_can_compare_the_same_logical_contextual_model(self):
        records=[dict(participant=f'P{i//3}',label='joy',base='ABSTAIN',logical_contextual='joy',contextual='joy',ridge='joy') for i in range(12)]
        result=p.cf_uncertainty(records,replicates=20,baselines=('logical_contextual',))
        self.assertEqual(result['comparisons']['contextual_minus_logical_contextual']['macro_f1_delta_ci95'],[0.,0.])
