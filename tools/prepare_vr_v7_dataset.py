"""Versioned V7 BC data: same-decision raw observations/actions, whole-trial splits.

The original binary .demo stores previous actions; it supplies only the schema
and protobuf template here. Never shift raw targets, infer hands, or alter sources.
"""
import argparse
import copy
import csv
import json
from pathlib import Path
import random

import numpy as np
from google.protobuf.internal.decoder import _DecodeVarint32
from mlagents.trainers.demo_loader import INITIAL_POS, load_demonstration, write_demo
from mlagents_envs.communicator_objects.brain_parameters_pb2 import BrainParametersProto
from mlagents_envs.communicator_objects.demonstration_meta_pb2 import DemonstrationMetaProto
from imitation_pipeline import classify, fingerprint, LABELS, load_dataset, sha256
from multivehicle_v7 import BEHAVIOR, SCHEMA, FACING_BEHAVIOR, FACING_SCHEMA, FACING_SIZE
from multivehicle_v7 import RISK_BEHAVIOR, RISK_SCHEMA, RISK_SIZE

SPEEDS={'forward_mps':4.5,'backward_mps':4.5,'walk_threshold_mps':2.21,'stop_threshold_mps':.05}


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def read_trial(source,demo):
    link=json.loads(demo.with_suffix('.demo.json').read_text())
    if (link['observation_size'],link['action_size'],link['observation_schema'])!=(125,8,SCHEMA):raise ValueError('Wrong source schema')
    raw=(source/'raw'/link['raw_trial_relative_path']).resolve()
    if not raw.is_relative_to((source/'raw').resolve()):raise ValueError('Unsafe raw path')
    meta=json.loads((raw/'metadata.json').read_text());quality=json.loads((raw/'demo_hand_quality.json').read_text())
    if meta['outcome']!='success' or not quality['passed'] or quality['invalid_samples']!=0:
        raise ValueError('Only accepted, tracked successful trials are eligible')
    rows=csv_rows(raw/'training_samples.csv')
    times=np.array([float(r['timestamp']) for r in rows]);ids=np.array([int(r['sample_index']) for r in rows])
    if np.any(np.diff(times)<=0) or np.any(np.diff(ids)!=1):raise ValueError('Nonmonotonic raw decision stream')
    keys=[f'action_{side}_hand_local_{axis}_m' for side in ('left','right') for axis in 'xyz']
    selected=[i for i,r in enumerate(rows) if r['hand_targets_tracked']=='true']
    obs=np.asarray([[float(rows[i][f'obs_{k:02d}']) for k in range(125)] for i in selected],np.float32)
    actions=np.asarray([[float(rows[i]['action_velocity_x']),float(rows[i]['action_velocity_z']),
                         *[float(rows[i][k])/2 for k in keys]] for i in selected],np.float32)
    facings=np.asarray([[float(rows[i]['facing_x']),float(rows[i]['facing_z'])] for i in selected],np.float32)
    if len(obs)<10 or not np.isfinite(obs).all() or not np.isfinite(actions).all() or not np.isfinite(facings).all():raise ValueError('Bad raw values')
    if np.abs(obs).max()>1.00001 or np.abs(actions).max()>1.00001 or np.linalg.norm(actions[:,:2],axis=1).max()>1.00001:raise ValueError('Out-of-range raw features/actions')
    r=rows[selected[0]];pos={a:float(r['position_'+a]) for a in 'xyz'}
    first=obs[0]
    if first[2]>=.99999:raise ValueError('Cannot reconstruct clipped first goal distance')
    goal={'x':pos['x']+float(first[0]*first[2]*20),'y':0.,'z':pos['z']+float(first[1]*first[2]*20)}
    face=facings[0].astype(float)
    if np.linalg.norm(face)<.001:raise ValueError('Missing initial facing')
    face/=np.linalg.norm(face)
    start={'name':demo.name,'position':pos,'goal':goal,'facing':{'x':float(face[0]),'y':0.,'z':float(face[1])}}
    files={p.name:sha256(p) for p in raw.iterdir() if p.is_file()}
    lineage={'name':demo.name,'original_demo_sha256':sha256(demo),'raw_trial':link['raw_trial_relative_path'],
             'raw_files_sha256':files,'raw_rows':len(rows),'selected_rows':selected,
             'dropped_tracking_rows':[i for i in range(len(rows)) if i not in set(selected)],
             'supervised_rows':len(obs),'hand_quality':quality}
    return obs,actions,facings,start,lineage


def prepare(source,output,catalog,selection,seed=24680,*,with_facing=False,with_risk=False):
    source=source.resolve();output=output.resolve();catalog=catalog.resolve()
    if output.exists() or catalog.exists():raise FileExistsError('Never overwrite a prepared dataset/catalogue')
    with_facing = with_facing or with_risk
    behavior, schema, size = (RISK_BEHAVIOR,RISK_SCHEMA,RISK_SIZE) if with_risk else (
        (FACING_BEHAVIOR,FACING_SCHEMA,FACING_SIZE) if with_facing else (BEHAVIOR,SCHEMA,125))
    if with_risk:
        from v7_forecast_risk import encode, CONTRACT as risk_contract
    demos=sorted((source/'demos').glob('*.demo'))
    if selection=='latest50':
        if len(demos)<50:raise ValueError('Need 50 source demos')
        # Source mtime copied by adb, receipt UTC metadata controls order instead.
        def date(p):
            link=json.loads(p.with_suffix('.demo.json').read_text())
            return json.loads((source/'raw'/link['raw_trial_relative_path']/'metadata.json').read_text())['start_time_utc']
        demos=sorted(demos,key=date)[-50:]
    if len(demos)<10:raise ValueError('Need >=10 whole recordings')
    if len({sha256(p) for p in demos})!=len(demos):raise ValueError('Duplicate binary source recordings')
    raw_trials=[json.loads(p.with_suffix('.demo.json').read_text())['raw_trial_relative_path'] for p in demos]
    if len(set(raw_trials))!=len(demos):raise ValueError('Multiple binary files linked to the same raw trial')
    random.Random(seed).shuffle(demos)
    n=max(1,round(len(demos)*.1));groups={'validation':demos[:n],'test':demos[n:2*n],'train':demos[2*n:]}
    pending=[];arrays={};splits={};lineage=[];starts=[];label_counts={}
    for split,paths in groups.items():
        xs=[];ys=[];fs=[];ids=[];records=[]
        for file_id,demo in enumerate(paths):
            x,y,f,start,record=read_trial(source,demo)
            if with_facing:
                if not np.allclose(np.linalg.norm(f,axis=1),1,rtol=0,atol=2e-6):
                    raise ValueError('Missing or nonunit current body facing: '+demo.name)
                x=np.concatenate((x,f),axis=1)
            if with_risk:
                x=encode(x)
            spec,pairs,_=load_demonstration(str(demo))
            if spec.observation_specs[0].shape!=(125,) or spec.action_spec.continuous_size!=8:raise ValueError('Binary source schema mismatch')
            payload=demo.read_bytes();length,offset=_DecodeVarint32(payload,0)
            meta=DemonstrationMetaProto.FromString(payload[offset:offset+length])
            length,offset=_DecodeVarint32(payload,INITIAL_POS)
            brain=BrainParametersProto.FromString(payload[offset:offset+length]);brain.brain_name=behavior
            converted=[]
            for obs,action in zip(x,y):
                pair=copy.deepcopy(pairs[0]);pair.agent_info.done=False;pair.agent_info.reward=0
                vector=pair.agent_info.observations[0]
                vector.shape[0]=size
                data=vector.float_data.data;del data[:];data.extend(obs)
                del pair.action_info.vector_actions_deprecated[:]
                data=pair.action_info.continuous_actions;del data[:];data.extend(action)
                converted.append(pair)
            terminal=copy.deepcopy(converted[-1]);terminal.agent_info.done=True;converted.append(terminal)
            meta.number_steps=len(converted)
            pending.append((split,demo.name,meta,brain,converted))
            xs.append(x);ys.append(y);fs.append(f);ids.extend([file_id]*len(x))
            records.append({'name':demo.name,'decisions':len(x)})
            record.update(split=split);lineage.append(record);start.update(split=split);starts.append(start)
        for suffix,values in [('obs',xs),('actions',ys),('facings',fs)]:arrays[split+'_'+suffix]=np.concatenate(values)
        arrays[split+'_file_ids']=np.asarray(ids,np.int32);splits[split]=records
        labels=classify(arrays[split+'_obs'],arrays[split+'_actions'],SPEEDS,None,arrays[split+'_facings'])
        label_counts[split]={name:int((labels==i).sum()) for i,name in enumerate(LABELS)}
    output.mkdir(parents=True)
    for split,name,meta,brain,pairs in pending:
        (output/split).mkdir(exist_ok=True);path=output/split/name;write_demo(str(path),meta,brain,pairs)
        record=next(r for r in splits[split] if r['name']==name);record['sha256']=sha256(path)
        # Read the derivative back, independently of arrays used by the BC extension.
        saved_spec,saved,_=load_demonstration(str(path));i=next(i for i,r in enumerate(splits[split]) if r['name']==name)
        if saved_spec.observation_specs[0].shape!=(size,) or saved_spec.action_spec.continuous_size!=8:
            raise ValueError('Prepared binary shape mismatch: '+name)
        mask=arrays[split+'_file_ids']==i
        actual=np.array([p.action_info.continuous_actions for p in saved[:-1]],np.float32)
        np.testing.assert_array_equal(actual,arrays[split+'_actions'][mask])
        if with_facing:
            observed=np.asarray([p.agent_info.observations[0].float_data.data for p in saved[:-1]],np.float32)
            np.testing.assert_array_equal(observed,arrays[split+'_obs'][mask])
    np.savez_compressed(output/'samples.npz',**arrays)
    manifest={'schema_version':1,'observations':size,'actions':8,'observation_schema':schema,'seed':seed,
        'source':str(source),'selection':selection,'original_file_count':len(demos),'unique_file_count':len(demos),
        'group_unit':'Whole raw trial/recording; no frame leakage across splits',
        'splits':splits,'sample_counts':{s:len(arrays[s+'_obs']) for s in groups},'label_counts':label_counts,
        'samples_sha256':sha256(output/'samples.npz'),'fingerprint':fingerprint(splits),
        'speed_mapping':SPEEDS,'motor_contract':'world_velocity_uniform_4p5_v1','class_facing_indices':None,
        'auxiliary_facings':('Class metrics use the same raw facing as input indices 109/110' if with_risk else
                            'Class metrics use the same raw facing as input indices 125/126' if with_facing else
                            'Class metrics and BC row weights only; never policy input'),
        'synchronization_contract':'v7_raw_same_decision_v1','controller_profile':'stable_facing_minimum_005_mps_v1',
        'hand_action_contract':'tracked_local_xyz_div2_v7'}
    if with_risk: manifest['forecast_risk_contract']=risk_contract
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (output/'synchronization.json').write_text(json.dumps({'files':lineage,'source_binary_action_delay_decisions':1,
        'target_contract':'Exact same-row raw action and hand target, no shift/interpolation; binary post-goal tail discarded'},indent=2),encoding='utf-8')
    catalog.parent.mkdir(parents=True,exist_ok=True)
    catalog.write_text(json.dumps({'contract':'v7_raw_same_decision_v1','datasetFingerprint':manifest['fingerprint'],
        'poses':[p for p in starts if p['split']=='train']},indent=2),encoding='utf-8')
    for r in lineage:
        if sha256(source/'demos'/r['name'])!=r['original_demo_sha256']:raise ValueError('Source binary changed')
        for name,digest in r['raw_files_sha256'].items():
            if sha256(source/'raw'/r['raw_trial']/name)!=digest:raise ValueError('Source raw changed')
    load_dataset(output)
    print(json.dumps({'dataset':str(output),'recordings':len(demos),'whole_trial_splits':{s:len(v) for s,v in splits.items()},
        'samples':manifest['sample_counts'],'fingerprint':manifest['fingerprint'],'all_original_hashes_unchanged':True},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--catalog',type=Path,required=True);p.add_argument('--selection',choices=['all','latest50'],required=True)
    variant=p.add_mutually_exclusive_group()
    variant.add_argument('--with-facing',action='store_true',help='Append raw decision facing X/Z; write a separate 127D dataset')
    variant.add_argument('--with-risk',action='store_true',help='Write a separate Risk115 dataset with facing and no TTC')
    a=p.parse_args();prepare(a.source,a.output,a.catalog,a.selection,with_facing=a.with_facing,with_risk=a.with_risk)
