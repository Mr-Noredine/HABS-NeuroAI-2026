import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


def toy_rows(prefix, subjects=6):
    return [dict(participant=f'{prefix}{s}', day='1', marker=i, video='toy.mp4',
                 label='joy' if x > .173 else 'fear', eeg__early_alpha_frontal=x,
                 quality__eeg_valid=1., rating_valence=9.)
            for s in range(subjects) for i, x in enumerate(np.linspace(-1, 1, 80))]


class V3Tests(unittest.TestCase):
    def test_official_import_does_not_load_experimental_configuration(self):
        import subprocess
        import sys
        code="from process import process; import sys; assert 'experiments.legacy' not in sys.modules"
        completed=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True)
        self.assertEqual(completed.returncode,0,completed.stderr)

    def test_config_defaults_full_clean_and_rejects_silent_typos(self):
        from habs.config import Config
        config=Config.load()
        self.assertEqual((config.source,config.target,config.max_participants,config.max_trials),
                         ('PREPROCESSED','emotion',0,0))
        with self.assertRaises(ValueError): Config.from_dict({'featurez': {}})
        with self.assertRaises(ValueError): Config.from_dict({'evaluation': {'folds': 1}})
        with self.assertRaises(ValueError): Config.from_dict({'features': {'windows': [[1,1]]}})

    def test_participant_folds_and_inner_roles_never_overlap(self):
        from habs.data import subject_folds
        folds=subject_folds(toy_rows('P',12),4,2026)
        test=[]
        for f in folds:
            d,v,t=(set(f[k]) for k in ('discovery_subjects','validation_subjects','test_subjects'))
            self.assertFalse(d&v or d&t or v&t)
            self.assertEqual(d|v|t,{f'P{i}' for i in range(12)})
            test+=list(t)
        self.assertEqual(len(test),len(set(test)))

    def test_temporal_features_detect_change_and_keep_quality_separate(self):
        from habs.features import FeatureEngine, predictor_fields
        from habs.config import FeatureConfig
        fs=128.; t=np.arange(10*128)/fs
        signals=np.array([np.sin(2*np.pi*10*t+p)*(1+2*(t>5)) for p in (0,.4,.8,1.2)])*20
        raw={'eeg':signals,'eeg_names':['F3','F4','P3','P4'],'eeg_fs':fs,
             'ecg':None,'gsr':None,'resp':None}
        features=FeatureEngine(FeatureConfig()).from_raw(raw)
        self.assertGreater(features['eeg__delta_alpha_posterior'],.5)
        self.assertTrue(np.isnan(features['ecg__early_bpm']))
        fields=predictor_fields(features)
        self.assertTrue(fields)
        self.assertFalse(any(f.startswith('quality__') for f in fields))
        self.assertEqual(predictor_fields({'eeg__made_up':3.,'rating_valence':9.,'participant':1}),[])

    def test_rule_paths_learn_thresholds_and_validation_does_not_propose(self):
        from habs.learning import learn_symbolic
        from habs.config import RuleConfig
        from habs.reasoning import nf_infer
        d,v=toy_rows('D'),toy_rows('V')
        config=RuleConfig(trees=12,max_depth=2,min_support=8,min_subjects=2,rules_per_class=3)
        a=learn_symbolic(d,v,['eeg__early_alpha_frontal'],config,2026)
        reversed_v=[dict(r,label='neutral') for r in v]
        b=learn_symbolic(d,reversed_v,['eeg__early_alpha_frontal'],config,2026)
        self.assertEqual(a['candidates'],b['candidates'])
        self.assertEqual(a['provenance']['context_candidates'],b['provenance']['context_candidates'])
        self.assertEqual(b['theory']['rules'],[])
        self.assertGreater(len(a['theory']['rules']),0)
        self.assertFalse(any(p['field'].startswith('quality__') for p in a['catalog']['predicates'].values()))
        self.assertEqual(nf_infer(a['graph'],a['catalog'],{'eeg__early_alpha_frontal':.9})['decision'],'joy')
        self.assertEqual(nf_infer(a['graph'],a['catalog'],{'eeg__early_alpha_frontal':-.9})['decision'],'fear')

    def test_prepared_reasoner_matches_boolean_core_with_nested_exceptions(self):
        from habs.reasoning import nf_compile,nf_infer,PreparedReasoner
        cat={'schema_version':1,'features':['x','q'],'predicates':{
             'x':{'field':'x','op':'gt','value':0.},'q':{'field':'q','op':'gt','value':0.}}}
        theory={'rules':[{'id':'r','conclusion':'joy','conditions':['x']}],
                'preferences':[], 'exceptions':[
                {'id':'bad','conditions':['q'],'target_kind':'rule','target':'r'},
                {'id':'rescue','conditions':['x'],'target_kind':'exception','target':'bad'}]}
        graph=nf_compile(theory,cat); prepared=PreparedReasoner(graph,cat)
        for x,q in [(1,1),(-1,1),(1,-1),(float('nan'),1)]:
            facts={'x':x,'q':q}
            expected=nf_infer(graph,cat,facts)
            actual=prepared.infer(facts,detail=True)
            self.assertEqual(actual['decision'],expected['decision'])
            self.assertEqual(actual['states'],expected['states'])

    def test_strict_labels_exclude_duplicate_keys_before_filtering(self):
        from habs.data import load_labels
        import pandas as pd
        row=dict(participant_id='P001',day=1,start_marker=101,video='v.mp4',final_emotion_label='joy')
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'labels_train.csv'
            pd.DataFrame([row,dict(row,final_emotion_label='TESTSUBJECT'),
                          dict(row,participant_id='P002',flagged_outliers=1),
                          dict(row,participant_id='P003')]).to_csv(path,index=False)
            labels,audit=load_labels(path)
            self.assertEqual(set(k[0] for k in labels),{'P003'})
            self.assertEqual(audit['ambiguous_keys'],1)

    def test_ridge_normalization_fits_training_only(self):
        from habs.learning import fit_ridge,predict_ridge
        rows=toy_rows('D')
        model=fit_ridge(rows,['eeg__early_alpha_frontal'],8.)
        before=copy.deepcopy(model)
        probabilities=predict_ridge(model,[{'eeg__early_alpha_frontal':1e9,'label':'fear'}])
        self.assertEqual(model,before)
        self.assertEqual(probabilities.shape,(1,12))
        self.assertAlmostEqual(float(probabilities.sum()),1.)
        json.dumps(model,allow_nan=False)

    def test_pipeline_checkpoints_and_regenerates_deployment_graph(self):
        from habs.pipeline import run_table
        from habs.config import Config
        rows=toy_rows('P',12)
        config=Config.from_dict({'workers':1,'rules':{'trees':4,'max_depth':2,'min_support':8,'min_subjects':2},
                                'evaluation':{'folds':2,'ridge_alphas':[8.],'bootstrap':10}})
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)
            report=run_table(rows,out,config)
            self.assertEqual(report['trials'],len(rows))
            self.assertTrue((out/'final_graph/bundle.json').exists())
            self.assertTrue((out/'fold_0/predictions.json').exists())
            stamp=(out/'fold_0/predictions.json').stat().st_mtime_ns
            again=run_table(rows,out,config)
            self.assertEqual(report,again)
            self.assertEqual(stamp,(out/'fold_0/predictions.json').stat().st_mtime_ns)
            altered=copy.deepcopy(rows);altered[0]['eeg__early_alpha_frontal']=99.
            with self.assertRaisesRegex(ValueError,'identit|incompatible'):
                run_table(altered,out,config)
            bundle=out/'final_graph/expertise_graph.json'
            original=bundle.read_text();bundle.write_text('{}')
            with self.assertRaisesRegex(ValueError,'[Ii]ntégrité|intégrité'):
                run_table(rows,out,config)
            bundle.write_text(original)

    def test_abstention_is_error_and_matched_coverage_is_per_subject(self):
        from habs.evaluation import metrics,matched_coverage
        truth=['joy','fear','joy','fear']
        pred=['joy','ABSTAIN','ABSTAIN','fear']
        score=metrics(truth,pred)
        self.assertEqual(score['accuracy'],.5)
        self.assertEqual(score['coverage'],.5)
        self.assertEqual(score['selective_accuracy'],1.)
        rows=[dict(participant=p,label=y) for p,y in zip(['A','A','B','B'],truth)]
        prob=np.full((4,12),.01);prob[:,4]=[.8,.9,.7,.6]
        result=matched_coverage(rows,pred,prob)
        self.assertEqual(result['coverage'],.5)
        self.assertEqual(result['n_decisions'],2)

    def test_legacy_reference_still_checks_original_implementation(self):
        import inspect
        from experiments import legacy
        # Moving the module must not turn the original-reference check into a skip.
        reference=legacy.reference_source()
        self.assertTrue(reference.is_file())
        self.assertEqual(reference.name,'noesis_net.py')

    def test_bdf_collection_cache_and_segment_alignment(self):
        from datetime import datetime
        import pyedflib
        import pandas as pd
        from habs.config import Config
        from habs.data import collect
        config=Config.from_dict({'workers':1})
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);folder=root/'PREPROCESSED/P001';folder.mkdir(parents=True)
            path=folder/'P001_day-1_task-emotion-video_multimodal.bdf'
            rate=128;time=np.arange(rate*20)/rate
            channels=['F3','F4','P3','P4']
            header=[dict(label=name,dimension='uV',sample_frequency=rate,physical_min=-500,physical_max=500,
                         digital_min=-8388608,digital_max=8388607,transducer='',prefilter='') for name in channels]
            with pyedflib.EdfWriter(str(path),4,file_type=pyedflib.FILETYPE_BDFPLUS) as writer:
                writer.setSignalHeaders(header)
                writer.setStartdatetime(datetime(2026,1,1))
                writer.writeSamples([20*np.sin(2*np.pi*(8+i)*time) for i in range(4)])
            mapping={'stream_map':{'stream':{'eeg':{'channel_ranges':[0,3],
                'correction':{'RecordType':'eeg','Channels':[{'name':n} for n in channels]}}}}}
            path.with_suffix('.record_map').write_text(json.dumps(mapping))
            metadata=dict(dataset_export={'segments':{'emotion-video':{'file':path.name,
                'metadata_time_origin_s':100.,'duration_s':20.}}},events=[
                dict(trial_type='emotion_video',marker_id=101,onset_s=100.,duration_s=10.,media_file='a.mp4'),
                dict(trial_type='emotion_video',marker_id=102,onset_s=110.,duration_s=10.,media_file='b.mp4')])
            meta=folder/'P001_day-1_metadata.json';meta.write_text(json.dumps(metadata))
            pd.DataFrame([dict(participant_id='P001',day=1,start_marker=m,video=v,final_emotion_label='joy')
                          for m,v in [(101,'a.mp4'),(102,'b.mp4')]]).to_csv(root/'labels_train.csv',index=False)
            import time as clock
            with self.assertRaises(TimeoutError):
                collect(root,root/'out',config,deadline=clock.monotonic()-1.)
            self.assertFalse(list((root/'out/sessions').glob('*.json')))
            rows,audit=collect(root,root/'out',config)
            self.assertEqual([r['onset_s'] for r in rows],[0.,10.])
            _,again=collect(root,root/'out',config)
            self.assertTrue(again['sessions'][0]['cache_hit'])
            metadata['events'][0]['onset_s']=100.1;meta.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError,'Cache incompatible'):
                collect(root,root/'out',config)


if __name__=='__main__': unittest.main()
