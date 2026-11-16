import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
try:
    import torch
except ImportError:
    torch = None
import process as p


@unittest.skipIf(torch is None, 'PyTorch optionnel absent de cet environnement')
class DifferentiableExpertTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def require(self):
        self.assertTrue(callable(getattr(p,'bp_graph_model',None)), 'Differentiable HABS graph is not implemented')

    def toy(self):
        cat={'schema_version':1,'features':['signal','context'],'predicates':{
            'signal':{'field':'signal','op':'gt','value':0.},
            'up':{'field':'context','op':'gt','value':0.},
            'down':{'field':'context','op':'lte','value':0.}}}
        theory={'rules':[{'id':'j','conclusion':'joy','conditions':['signal']},
                         {'id':'f','conclusion':'fear','conditions':['signal']}],
                'exceptions':[],
                'preferences':[{'id':'cf_p_j','winner':'j','loser':'f','conditions':['up']},
                               {'id':'cf_p_f','winner':'f','loser':'j','conditions':['down']}]}
        return p.nf_compile(theory,cat),cat

    def test_binary_limit_matches_original_graph_states(self):
        self.require()
        graph,cat=self.toy()
        model=p.bp_graph_model(graph,cat,[],steps=80,damping=1.,conflict_weight=1.)
        rows=[{'signal':1.,'context':1.},{'signal':1.,'context':-1.},{'context':1.}]
        obs=p.bp_observations(cat,rows)
        with torch.no_grad(): I,O=model.states(torch.tensor(obs,dtype=torch.float64))
        for i,row in enumerate(rows):
            expected=p.nf_infer(graph,cat,row)['states']
            for n in model.node_ids:
                if n in expected:
                    self.assertEqual((float(I[i,model.index[n]]),float(O[i,model.index[n]])),tuple(expected[n]))

    def test_meta_effect_gradient_matches_central_difference(self):
        self.require()
        graph,cat=self.toy()
        model=p.bp_graph_model(graph,cat,['effect:cf_p_j','effect:cf_p_f'],steps=16)
        obs=torch.tensor(p.bp_observations(cat,[{'signal':1.,'context':1.}]),dtype=torch.float64)
        target=torch.tensor([p.EMOTIONS.index('joy')])
        loss=torch.nn.functional.cross_entropy(model(obs),target)
        loss.backward()
        actual=model.meta_logits.grad[0].item()
        self.assertGreater(abs(actual),1e-6)
        with torch.no_grad():
            start=model.meta_logits[0].item();eps=1e-5
            model.meta_logits[0]=start+eps;plus=torch.nn.functional.cross_entropy(model(obs),target).item()
            model.meta_logits[0]=start-eps;minus=torch.nn.functional.cross_entropy(model(obs),target).item()
            model.meta_logits[0]=start
        self.assertAlmostEqual(actual,(plus-minus)/(2*eps),places=5)

    def test_learning_reduces_loss_without_changing_structural_weights(self):
        self.require()
        graph,cat=self.toy()
        model=p.bp_graph_model(graph,cat,['effect:cf_p_j','effect:cf_p_f'],steps=16)
        obs=torch.tensor(p.bp_observations(cat,[{'signal':1.,'context':s} for s in [1.,-1.]*4]),dtype=torch.float64)
        y=torch.tensor([p.EMOTIONS.index('joy'),p.EMOTIONS.index('fear')]*4)
        before=torch.nn.functional.cross_entropy(model(obs),y).item()
        fixed=model.fixed_weights.clone()
        opt=torch.optim.Adam(model.parameters(),lr=.1)
        for _ in range(20):
            opt.zero_grad();loss=torch.nn.functional.cross_entropy(model(obs),y);loss.backward();opt.step()
        after=torch.nn.functional.cross_entropy(model(obs),y).item()
        self.assertLess(after,before*.8)
        self.assertTrue(torch.equal(fixed,model.fixed_weights))
        self.assertEqual([name for name,_ in model.named_parameters()],['meta_logits'])

    def test_only_meta_effects_can_be_trainable(self):
        self.require()
        graph,cat=self.toy()
        with self.assertRaisesRegex(ValueError,'effet'):
            p.bp_graph_model(graph,cat,['support:j'])

    def test_export_reload_and_hardening(self):
        self.require()
        graph,cat=self.toy()
        model=p.bp_graph_model(graph,cat,['effect:cf_p_j','effect:cf_p_f'],steps=16)
        with torch.no_grad():model.meta_logits[:]=torch.tensor([3.,-3.],dtype=torch.float64)
        payload=model.export()
        clone=p.bp_graph_model(graph,cat,payload['trainable_effects'],steps=payload['steps'],damping=payload['damping'],conflict_weight=payload['conflict_weight'])
        clone.load_export(json.loads(json.dumps(payload)))
        obs=torch.tensor(p.bp_observations(cat,[{'signal':1.,'context':1.}]),dtype=torch.float64)
        self.assertTrue(torch.equal(model(obs),clone(obs)))
        hardened=p.bp_harden(graph,cat,payload)
        self.assertEqual([r['id'] for r in hardened['theory']['preferences']],['cf_p_j'])
        self.assertEqual(p.nf_infer(hardened,cat,{'signal':1.,'context':1.})['decision'],'joy')
        corrupted=copy.deepcopy(payload);corrupted['graph_sha256']='bad'
        with self.assertRaisesRegex(ValueError,'graphe'):
            clone.load_export(corrupted)

    def test_missing_observations_cannot_be_learned_as_true(self):
        self.require()
        graph,cat=self.toy();model=p.bp_graph_model(graph,cat,['effect:cf_p_j'])
        obs=p.bp_observations(cat,[{'signal':float('nan'),'context':float('nan')}])
        self.assertEqual(float(obs.sum()),0.)
        with torch.no_grad():I,O=model.states(torch.tensor(obs,dtype=torch.float64))
        for i,n in enumerate(model.premises):
            self.assertEqual(float(I[0,model.index[n]]),0.)
            self.assertEqual(float(O[0,model.index[n]]),1.)

    def test_small_supports_are_not_rounded_to_zero_in_dense_conflicts(self):
        self.require()
        _,cat=self.toy()
        theory={'rules':[{'id':f'r{i}','conclusion':'joy' if i%2 else 'fear','conditions':['signal']} for i in range(28)],
                'exceptions':[],'preferences':[]}
        graph=p.nf_compile(theory,cat)
        model=p.bp_graph_model(graph,cat,[],steps=24,conflict_weight=.99)
        obs=torch.tensor(p.bp_observations(cat,[{'signal':1.}]),dtype=torch.float64)
        with torch.no_grad():I,_=model.states(obs)
        self.assertGreater(float(I[0,model.index[graph['candidates']['joy']]]),0.)

    def test_candidate_selection_ignores_validation_fields_and_keeps_parents(self):
        self.assertTrue(callable(getattr(p,'bp_candidate_graph',None)), 'Candidate graph selection is missing')
        graph,cat=self.toy()
        candidates=[dict(id='cf_x_1',kind='exception',target='j',target_kind='rule',depth=1,
                         conditions=['down'],discovery_precision=.8,discovery_baseline=.5,discovery_support=20),
                    dict(id='cf_x_2',kind='exception',target='cf_x_1',target_kind='exception',depth=2,
                         conditions=['up'],discovery_precision=1.,discovery_baseline=.2,discovery_support=20)]
        bundle={'graph':graph,'catalog':cat,'provenance':{'candidates':candidates}}
        rows=[{'signal':1.,'context':s} for s in [1.,-1.]]
        a=p.bp_candidate_graph(bundle,rows,max_exceptions=2,max_preferences=0)
        altered=copy.deepcopy(bundle)
        for c in altered['provenance']['candidates']:c['validation_precision']=0.
        b=p.bp_candidate_graph(altered,rows,max_exceptions=2,max_preferences=0)
        self.assertEqual(a['graph'],b['graph'])
        self.assertEqual(len(a['graph']['theory']['exceptions']),2)
        self.assertEqual(len(a['base_graph']['theory']['preferences']),0)

    def test_probability_metrics_distinguish_uniform_and_perfect_predictions(self):
        self.assertTrue(callable(getattr(p,'bp_probabilistic_metrics',None)), 'Held-out calibration metrics are missing')
        y=np.tile(np.arange(12),2)
        perfect=p.bp_probabilistic_metrics(np.eye(12)[y],y)
        self.assertEqual(perfect['nll'],0.)
        self.assertEqual(perfect['brier'],0.)
        self.assertEqual(perfect['ece_10_bins'],0.)
        uniform=p.bp_probabilistic_metrics(np.ones((24,12))/12,y)
        self.assertAlmostEqual(uniform['nll'],float(np.log(12)))
        self.assertAlmostEqual(uniform['brier'],11/12)
        self.assertAlmostEqual(uniform['ece_10_bins'],0.)

    def test_invalid_training_budget_rejected_before_reading_data(self):
        with self.assertRaisesRegex(ValueError,'budget'):
            p.bp_evaluate('missing','missing','missing','missing','missing',epochs=0)

    def test_nll_does_not_clip_valid_tiny_target_probabilities(self):
        probability=np.zeros((1,12));probability[0,0]=1e-120;probability[0,1]=1.-1e-120
        metrics=p.bp_probabilistic_metrics(probability,np.array([0]))
        self.assertAlmostEqual(metrics['nll'],-float(np.log(1e-120)))
