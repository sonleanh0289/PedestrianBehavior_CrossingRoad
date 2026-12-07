"""V7-only BC recovery-window sampling; labels/splits/observations stay unchanged."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from imitation_pipeline import classify, LABELS, sha256
from multivehicle_v7 import CONTRACTS

PROFILE='v7_recovery_windows_v1'


def recovery_windows(times, movement_x):
    """Stable X-negative -> optional near-zero -> X-positive in same recording.

    Both signed bouts last >=0.2s, |vx| > 0.1m/s; middle <=2s. A short
    interruption or missing-row gap cannot be bridged. Enlarge selected event
    to 0.5s before the end of the negative bout and 0.5s after the positive
    bout starts. Offline labels locate examples only; they are never inputs.
    """
    t=np.asarray(times,dtype=np.float64);x=np.asarray(movement_x,dtype=np.float64)
    if len(t)!=len(x) or not len(t) or not np.isfinite(t).all() or not np.isfinite(x).all() or np.any(np.diff(t)<=0):
        raise ValueError('Invalid times or movement action')
    label=np.where(x > .1/4.5,1,np.where(x < -.1/4.5,-1,0))
    edges=np.r_[0,np.flatnonzero((label[1:]!=label[:-1]) | (np.diff(t)>.060001))+1,len(t)]
    runs=[]
    for a,b in zip(edges[:-1],edges[1:]):
        runs.append((int(label[a]),int(a),int(b),float(t[b-1]-t[a]+.02)))
    mask=np.zeros(len(t),bool);events=[]
    for k,(direction,a,b,duration) in enumerate(runs):
        if direction!=-1 or duration<.2-1e-7:continue
        j=k+1
        while j<len(runs) and runs[j][0]==0:j+=1
        if j>=len(runs) or runs[j][0]!=1 or runs[j][3]<.2-1e-7:continue
        _,c,d,_=runs[j]
        if t[c]-t[b-1]>2.000001 or np.any(np.diff(t[b-1:c+1])>.060001):continue
        lo=max(a,int(np.searchsorted(t,t[b-1]-.5,'left')))
        hi=min(len(t),int(np.searchsorted(t,t[c]+.5,'right')))
        mask[lo:hi]=True
        events.append({'negative_start':float(t[a]),'negative_end':float(t[b-1]),
                       'positive_start':float(t[c]),'window_start':float(t[lo]),'window_end':float(t[hi-1])})
    return mask,events


def build_plan(dataset,manifest,arrays):
    dataset=Path(dataset)
    if (not any((manifest['observations'],manifest.get('observation_schema'))==(width,schema)
                for width,schema,_ in CONTRACTS.values()) or manifest.get('synchronization_contract')!='v7_raw_same_decision_v1'):
        raise ValueError('Recovery sampler requires a raw-aligned V7 dataset')
    if np.any(arrays['train_obs'][:,0]<=0):raise ValueError('X-positive is not consistently toward the goal in this dataset')
    source=Path(manifest['source']).resolve();raw_root=(source/'raw').resolve()
    sync=json.loads((dataset/'synchronization.json').read_text(encoding='utf-8'))
    records={r['name']:r for r in sync['files'] if r['split']=='train'}
    ids=arrays['train_file_ids'];mask=np.zeros(len(ids),bool);audit=[]
    labels=classify(arrays['train_obs'],arrays['train_actions'],manifest['speed_mapping'],None,arrays['train_facings'])
    for i,item in enumerate(manifest['splits']['train']):
        r=records[item['name']];path=(raw_root/r['raw_trial']/'training_samples.csv').resolve()
        if not path.is_relative_to(raw_root) or sha256(path)!=r['raw_files_sha256']['training_samples.csv']:
            raise ValueError('Original raw training lineage changed')
        with path.open(encoding='utf-8-sig',newline='') as f:raw=list(csv.DictReader(f))
        rows=r['selected_rows'];indices=np.flatnonzero(ids==i)
        if len(indices)!=len(rows) or len(indices)!=item['decisions'] or np.any(np.diff(indices)!=1):raise ValueError('Training trial order mismatch')
        t=np.array([float(raw[j]['timestamp']) for j in rows]);x=np.array([float(raw[j]['action_velocity_x']) for j in rows],np.float32)
        if not np.array_equal(x,arrays['train_actions'][indices,0]):raise ValueError('Raw and dataset action mismatch')
        selected,events=recovery_windows(t,x);mask[indices]=selected
        audit.append({'name':item['name'],'count':len(indices),'events':events,'selected_frames':int(selected.sum())})
    if not mask.any():raise ValueError('No recovery windows found')
    weights=np.ones(len(ids),np.float64);weights[mask]=4.;probability=weights/weights.sum()
    info={'profile':PROFILE,'split':'train only','samples':len(ids),'recordings':len(audit),'events':sum(len(r['events']) for r in audit),
        'recordings_with_events':sum(bool(r['events']) for r in audit),'event_threshold_mps_x':.1,'min_bout_seconds':.2,
        'max_neutral_gap_seconds':2.,'before_seconds':.5,'after_seconds':.5,'window_weight':4.,
        'dataset_fingerprint':manifest['fingerprint'],'samples_sha256':manifest['samples_sha256'],
        'probability_sha256':hashlib.sha256(probability.astype('<f8').tobytes()).hexdigest(),
        'sampling':'with replacement; same minibatch count and epochs as uniform reference',
        'class_loss_weights':'unchanged; computed on original full training split',
        'masks':{'recovery':{'frames':int(mask.sum()),'uniform_fraction':float(mask.mean()),'expected_sample_fraction':float(probability[mask].sum())}},
        'expected_class_fractions':{name:float(probability[labels==i].sum()) for i,name in enumerate(LABELS)},
        'records':audit,'limitations':['X sign is goal direction only for this scene; not a generic forward/backward label.',
        'Future labels identify training windows only, never policy inputs.', 'Same sampled frames supervise both hand and movement targets.']}
    return probability,{'recovery':mask},info
