import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import process as p


class Cohort304Tests(unittest.TestCase):
    def require(self):
        self.assertTrue(callable(getattr(p,'cohort_merge_frames',None)), 'Large cohort preparation is missing')

    def source(self):
        return pd.DataFrame([dict(participant='P001',recording='P001_day-1_task-emotion-video_multimodal',marker=10100,
                                  video='clip.mp4',label='high',rating_valence=9.,eeg_alpha_frontal=1.2,
                                  eeg_bad_channel_fraction=.1)])

    def labels(self):
        return pd.DataFrame([dict(participant_id='P001',day=1,start_marker=10100,video='clip.mp4',final_emotion_label='joy')])

    def test_joins_true_emotion_and_keeps_binary_labels_and_ratings_out_of_features(self):
        self.require()
        frame,audit=p.cohort_merge_frames([self.source()],self.labels())
        self.assertEqual(frame.label.tolist(),['joy'])
        self.assertEqual(frame['cached__eeg_alpha_frontal'].tolist(),[1.2])
        self.assertNotIn('rating_valence',frame)
        self.assertNotIn('cached__label',frame)
        self.assertEqual(audit['matched_rows'],1)
        features=p.nf_features(frame.to_dict('records'))
        self.assertEqual(features,['cached__eeg_alpha_frontal','quality__eeg_bad_channel_fraction'])
        self.assertEqual(p.nf_catalog(frame.to_dict('records'),features)['extractor'],'habs_cached_table_physical_v1')

    def test_conflicting_annotations_and_conflicting_source_duplicates_are_excluded(self):
        self.require()
        labels=pd.concat([self.labels(),self.labels().assign(final_emotion_label='fear')])
        frame,audit=p.cohort_merge_frames([self.source()],labels)
        self.assertEqual(len(frame),0)
        self.assertEqual(audit['ambiguous_annotation_rows'],1)
        with self.assertRaisesRegex(ValueError,'dupliqu'):
            p.cohort_merge_frames([self.source(),self.source().assign(eeg_alpha_frontal=9.)],self.labels())

    def test_subject_roles_do_not_overlap(self):
        self.assertTrue(callable(getattr(p,'cohort_subject_folds',None)))
        records=[dict(participant=f'P{i:03}') for i in range(304)]
        folds=p.cohort_subject_folds(records)
        tested=[]
        for fold in folds:
            d,v,t=[set(fold[k]) for k in ['discovery_subjects','validation_subjects','test_subjects']]
            self.assertEqual((len(d),len(v),len(t)),(152,76,76))
            self.assertFalse(d&v or d&t or v&t)
            tested.extend(t)
        self.assertEqual(len(set(tested)),304)
        self.assertEqual(len(tested),304)

    def test_new_ridge_is_serializable_and_ignores_test_labels(self):
        self.assertTrue(callable(getattr(p,'cohort_ridge_fit',None)))
        rows=[dict(participant=f'D{i//4}',label='joy' if i%2 else 'fear',cached__eeg_alpha_frontal=1. if i%2 else -1.) for i in range(48)]
        model=p.cohort_ridge_fit(rows,['cached__eeg_alpha_frontal'],alpha=8.)
        json.dumps(model,allow_nan=False)
        a=p.cf_ridge_probability(model,[dict(cached__eeg_alpha_frontal=1.,label='fear')])
        b=p.cf_ridge_probability(model,[dict(cached__eeg_alpha_frontal=1.,label='joy')])
        self.assertTrue(np.array_equal(a,b))
        self.assertEqual(p.EMOTIONS[int(a.argmax())],'joy')
