"""Labels stricts, partitions de participants et extraction reprenable par session."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
from .artifacts import source_identity, file_hash, write_json
from .constants import EMOTIONS
from .features import FeatureEngine, VERSION
from .reasoning import nf_hash
from .signals import normal_day, sensor_layout, session_events, gaze_layout


def trial_key(row):
    return (str(row['participant']),str(row['day']),int(row['marker']),str(row['video']))


def load_labels(path):
    table=pd.read_csv(path,low_memory=False)
    required={'participant_id','day','start_marker','video','final_emotion_label'}
    if not required<=set(table.columns): raise ValueError(f'Colonnes labels absentes : {required-set(table.columns)}')
    indexed={}; duplicates=set(); counts=Counter()
    for row in table.to_dict('records'):
        try:
            marker=float(row['start_marker'])
            if not np.isfinite(marker) or marker!=int(marker): raise ValueError('Marqueur non entier')
            key=(str(row['participant_id']).strip(),normal_day(row['day']),int(marker),
                 str(row['video']).strip().replace('\\','/').lower().split('/')[-1])
            if not key[1] or key[3] in ('','nan'): raise ValueError('Clé vide')
        except (TypeError,ValueError): counts['invalid_key']+=1; continue
        if key in indexed: duplicates.add(key)
        indexed[key]=row
    result={}
    for key,row in indexed.items():
        if key in duplicates: continue
        label=str(row['final_emotion_label']).strip().lower()
        if label not in EMOTIONS or key[0].upper().startswith('TEST'):
            counts['unlabelled_or_test']+=1; continue
        if pd.to_numeric(row.get('flagged_outliers',0),errors='coerce')==1:
            counts['flagged_outlier']+=1; continue
        result[key]={'label':label}
    return result,dict(counts,annotation_rows=len(table),ambiguous_keys=len(duplicates),eligible_trials=len(result))


def subject_folds(rows,k=4,seed=2026):
    people=sorted({r['participant'] for r in rows})
    if len(people)<max(6,k*2): raise ValueError('Participants insuffisants pour test et validation séparés')
    order=np.random.default_rng(seed).permutation(people)
    folds=[]
    for number,test in enumerate(np.array_split(order,k)):
        train=sorted(set(people)-set(test))
        inner=np.random.default_rng(seed+number+1).permutation(train)
        nv=max(2,len(inner)//3)
        folds.append(dict(fold=number,discovery_subjects=sorted(inner[nv:].tolist()),
                          validation_subjects=sorted(inner[:nv].tolist()),test_subjects=sorted(test.tolist())))
    return folds


def _clean_json(value):
    if isinstance(value,dict): return {k:_clean_json(v) for k,v in value.items()}
    if isinstance(value,list): return [_clean_json(v) for v in value]
    if isinstance(value,(float,np.floating)) and not np.isfinite(value): return None
    return value


def extractor_identity():
    base=Path(__file__).parent
    return {name:file_hash(base/name) for name in ('data.py','features.py','signals.py','constants.py','config.py')}


def _extract_recording(job):
    import pyedflib
    bdf,matches,feature_config,identity,cache,deadline=job
    if deadline is not None and time.monotonic()>deadline:
        raise TimeoutError('Budget extraction épuisé avant une session')
    cache=Path(cache)
    if cache.exists():
        value=json.loads(cache.read_text())
        if value['identity']==identity and value['rows_sha256']==nf_hash(value['rows']):
            return value['rows'],dict(value['audit'],cache_hit=True)
        raise ValueError(f'Cache incompatible : {cache}. Utiliser un autre répertoire de sortie.')
    rows=[]; errors=[]; started=time.monotonic()
    with pyedflib.EdfReader(str(bdf)) as reader:
        layout=sensor_layout(bdf,reader); engine=FeatureEngine(feature_config)
        gaze=None
        if feature_config.pupil:
            gaze=gaze_layout(bdf,reader,layout)
        for event,onset,key,label in matches:
            if deadline is not None and time.monotonic()>deadline:
                raise TimeoutError('Budget extraction épuisé entre deux essais')
            try:
                duration=float(event.get('duration_s') or 0)
                features=engine.from_reader(reader,layout,onset,duration,gaze=gaze)
                rows.append(dict(participant=key[0],day=key[1],marker=key[2],video=key[3],
                                 label=label,recording=bdf.stem,onset_s=float(onset),duration_s=duration,**features))
            except (ValueError,OSError) as exc:
                errors.append(dict(key=list(key),error=str(exc)))
    # Source replacement during extraction must invalidate the entire session.
    if source_identity(bdf)!=identity['bdf']: raise ValueError(f'BDF modifié pendant la lecture : {bdf}')
    for name in ('record_map','metadata'):
        if source_identity(identity[name]['path'],full=True)!=identity[name]:
            raise ValueError(f'Sidecar modifié pendant extraction : {name}')
    audit=dict(recording=bdf.name,matched=len(matches),extracted=len(rows),skipped=errors,
               seconds=time.monotonic()-started,cache_hit=False,pupil_alignment_available=gaze is not None)
    clean=_clean_json(rows)
    write_json(cache,dict(identity=identity,rows=clean,rows_sha256=nf_hash(clean),audit=audit))
    return clean,audit


def collect(data_dir,out_dir,config,deadline=None):
    if deadline is not None and time.monotonic()>deadline:
        raise TimeoutError('Budget extraction déjà épuisé')
    data_dir,out_dir=Path(data_dir),Path(out_dir)
    labels_path=data_dir/'labels_train.csv'
    if not labels_path.exists(): labels_path=data_dir/'labels.csv'
    labels,label_audit=load_labels(labels_path)
    labels_identity=source_identity(labels_path,full=True)
    recordings=sorted(data_dir.glob(f'{config.source}/P*/P*_task-emotion-video_*.bdf'))
    if not recordings: raise ValueError(f'Aucun BDF emotion-video sous {data_dir/config.source}')
    cache_dir=out_dir/'sessions'; cache_dir.mkdir(parents=True,exist_ok=True)
    jobs=[]; used=set(); seen=set(); audit=[]; matched_keys=set()
    code=extractor_identity()
    for bdf in recordings:
        person=bdf.parent.name
        if config.max_participants and person not in used and len(used)>=config.max_participants: continue
        found=re.search(r'_day-(\d+)_',bdf.name)
        if not found: raise ValueError(f'Jour absent : {bdf.name}')
        day=str(int(found[1])); matches=[]
        events=session_events(bdf,'emotion-video')
        if not events: audit.append(dict(recording=bdf.name,error='no_aligned_events')); continue
        for event,onset in events:
            try:
                value=float(event['marker_id'])
                if not np.isfinite(value) or value!=int(value): raise ValueError('Marqueur non entier')
                key=(person,day,int(value),str(event.get('media_file') or '').strip().replace('\\','/').lower().split('/')[-1])
            except (ValueError,KeyError,TypeError): continue
            if key not in labels: continue
            if key in seen: raise ValueError(f'Essai dupliqué dans les BDF : {key}')
            seen.add(key)
            matches.append((event,onset,key,labels[key]['label']))
        if config.max_trials: matches=matches[:config.max_trials]
        if not matches: continue
        matched_keys.update(m[2] for m in matches); used.add(person)
        meta=bdf.with_name(bdf.name.split('_task-')[0]+'_metadata.json')
        identity=dict(extractor=VERSION,code=code,features=_clean_json(config.to_dict()['features']),
                      bdf=source_identity(bdf),record_map=source_identity(bdf.with_suffix('.record_map'),full=True),
                      metadata=source_identity(meta,full=True),labels=labels_identity,
                      matches=[dict(key=list(m[2]),onset=m[1],duration=m[0].get('duration_s'),label=m[3]) for m in matches])
        jobs.append((bdf,matches,config.features,identity,cache_dir/(bdf.stem+'.json'),deadline))
    rows=[]
    print(f'[v3 extraction] {len(jobs)} sessions ; {len(used)} IDs ; {config.workers} workers',flush=True)
    # executor.map consumes bounded session-sized results, not complete BDF tensors.
    with ProcessPoolExecutor(max_workers=config.workers) as executor:
        for index,(part,session_audit) in enumerate(executor.map(_extract_recording,jobs),1):
            rows.extend(part); audit.append(session_audit)
            print(f'[v3 extraction] {index}/{len(jobs)} ; {len(rows)} essais',flush=True)
            write_json(out_dir/'progress.json',dict(stage='extraction',sessions_done=index,sessions_total=len(jobs),trials=len(rows)))
            if deadline is not None and time.monotonic()>deadline:
                raise TimeoutError('Budget extraction épuisé ; caches de sessions conservés')
    if source_identity(labels_path,full=True)!=labels_identity: raise ValueError('Annotations modifiées pendant extraction')
    if not rows: raise ValueError('Aucun essai admissible extrait')
    rows.sort(key=trial_key)
    if len({trial_key(r) for r in rows})!=len(rows): raise ValueError('Clés extraites dupliquées')
    details=dict(labels=label_audit,labels_source=labels_identity,extractor=VERSION,code=code,
                 eligible_unmatched=len(set(labels)-matched_keys),sessions=audit,
                 subjects=len({r['participant'] for r in rows}),trials=len(rows),
                 class_counts=dict(Counter(r['label'] for r in rows)),
                 source_fingerprint='BDF size+mtime_ns; sidecars/annotations/code SHA256; feature payload SHA256',
                 identity_limitation='participant IDs may refer to the same person across cohorts; no identity crosswalk supplied')
    frame=pd.DataFrame(rows); tmp=out_dir/'features.tsv.tmp'; frame.to_csv(tmp,sep='\t',index=False);tmp.replace(out_dir/'features.tsv')
    details['features_sha256']=file_hash(out_dir/'features.tsv')
    write_json(out_dir/'extraction.json',details)
    return rows,details
