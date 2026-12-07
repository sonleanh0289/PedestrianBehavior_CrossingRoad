"""Deterministic ONNX V7 rollouts, one fresh Unity process per fixed seed."""
import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from multivehicle_v7 import CONTRACTS, BEHAVIOR, RISK_BEHAVIOR, vehicle_presence_slice
from risk115_benchmark_suite import BLOCKS, NEAR_TRAFFIC_ETAS

ROOT=Path(__file__).resolve().parents[1]
FIXED_SEED_START = 91001
FIXED_SEED_COUNT = 100
NEAR_TRAFFIC_ENV=ROOT/'Builds/CrossingVRV7Risk115NearTrafficEval/CrossingVRV7Risk115NearTrafficEval.exe'
RISK115_REAR2_ENV=ROOT/'Builds/CrossingVRV7Risk115Rear2/CrossingVRV7Risk115Rear2.exe'
RISK115_FACING_RECOVERY_ENV=ROOT/'Builds/CrossingVRV7Risk115FacingRecoveryEval/CrossingVRV7Risk115FacingRecoveryEval.exe'
RISK115_BENCHMARK_BUILDS = {
    'original': {'normal': RISK115_REAR2_ENV, 'near': NEAR_TRAFFIC_ENV},
    'facing_recovery': {'normal': RISK115_FACING_RECOVERY_ENV, 'near': RISK115_FACING_RECOVERY_ENV},
}
MANEUVER_BEHAVIOR='PedestrianMultiVehicle133ManeuverV7'
MANEUVER_ENV=ROOT/'Builds/CrossingVRV7Maneuver133Trainer/CrossingVRV7Maneuver133Trainer.exe'
EVAL_SIZES={**{k: v[0] for k,v in CONTRACTS.items()}, MANEUVER_BEHAVIOR: 133}


def deterministic_model(path, observation_size=125):
    model=onnx.load(str(path));onnx.checker.check_model(model)
    graph=copy.deepcopy(model);needed={'deterministic_continuous_actions'};nodes=[]
    for node in reversed(graph.graph.node):
        if any(n in needed for n in node.output):nodes.append(node);needed.update(node.input)
    del graph.graph.node[:];graph.graph.node.extend(reversed(nodes))
    outputs=[x for x in graph.graph.output if x.name=='deterministic_continuous_actions']
    inputs=[x for x in graph.graph.input if x.name in needed]
    del graph.graph.output[:];graph.graph.output.extend(outputs)
    del graph.graph.input[:];graph.graph.input.extend(inputs)
    onnx.checker.check_model(graph)
    evaluator=ReferenceEvaluator(graph)
    sample=evaluator.run(['deterministic_continuous_actions'],{'obs_0':np.zeros((1,observation_size),np.float32)})[0]
    if sample.shape!=(1,8) or not np.isfinite(sample).all():raise ValueError('Model must match the observation contract and output 8 continuous actions')
    return evaluator


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True,help='V7 .onnx model matching the selected behavior')
    p.add_argument('--behavior',choices=EVAL_SIZES,default=BEHAVIOR)
    p.add_argument('--env',type=Path,default=ROOT/'Builds/CrossingVRV7Trainer51/CrossingVRV7Trainer51.exe')
    p.add_argument('--limit',type=int,metavar='N',
                   help='100 by default (or the block size with --benchmark-block); use a smaller number for diagnostics')
    p.add_argument('--port',type=int,default=5595)
    p.add_argument('--seed-start',type=int,choices=(FIXED_SEED_START,31001,71001),
                   help='91001 default; 31001 and 71001 reproduce historical suites with --limit 20')
    p.add_argument('--benchmark-block', choices=BLOCKS, help='Pick one block from the frozen Risk115 Common100 suite')
    p.add_argument('--benchmark-variant', choices=RISK115_BENCHMARK_BUILDS, default='original',
                   help='Select the pinned normal and near builds for a Common100 block')
    p.add_argument('--output-dir',type=Path,help='Optional new output directory (must not exist)')
    p.add_argument('--neutral-hands',action='store_true',help='Keep only visual hand targets at neutral pose; movement remains deterministic ONNX')
    p.add_argument('--near-traffic', action='store_true', help='Move the first vehicle to a verified front-bumper ETA (Risk115 eval build only)')
    a=p.parse_args(argv)
    exe=a.env.resolve()
    block = BLOCKS.get(a.benchmark_block)
    max_count = block.count if block is not None else FIXED_SEED_COUNT
    if a.limit is None:
        a.limit = max_count
    if not 1 <= a.limit <= max_count:
        p.error(f'--limit must be in [1, {max_count}]')
    if block is not None:
        expected_env = RISK115_BENCHMARK_BUILDS[a.benchmark_variant]['near' if block.near else 'normal']
        if (a.seed_start is not None or a.near_traffic or a.neutral_hands or a.behavior != RISK_BEHAVIOR
                or exe != expected_env.resolve()):
            p.error('A benchmark block fixes the seed set, traffic and executable for its variant')
        a.seed_start, a.near_traffic = block.seed_start, block.near
    else:
        if a.benchmark_variant != 'original' or exe == RISK115_FACING_RECOVERY_ENV.resolve():
            p.error('Facing Recovery uses a pinned Common100 block')
        a.seed_start = a.seed_start or FIXED_SEED_START
    return a


def main():
    a=parse_args();model=a.model.resolve();exe=a.env.resolve()
    block = BLOCKS.get(a.benchmark_block)
    if not model.is_file() or model.suffix.lower()!='.onnx':raise FileNotFoundError(model)
    if not exe.is_file():raise FileNotFoundError(exe)
    if block is None and (a.near_traffic != (exe == NEAR_TRAFFIC_ENV.resolve())
                          or (a.near_traffic and a.behavior != RISK_BEHAVIOR)):
        raise ValueError('Use the dedicated Risk115 near-traffic build and --near-traffic together')
    if (a.behavior == MANEUVER_BEHAVIOR) != (exe == MANEUVER_ENV.resolve()):
        raise ValueError('Maneuver133 requires its matching standalone trainer and ONNX')
    size=EVAL_SIZES[a.behavior]
    presence=vehicle_presence_slice(RISK_BEHAVIOR if a.behavior == MANEUVER_BEHAVIOR else a.behavior)
    evaluator=deterministic_model(model,size);digest=hashlib.sha256(model.read_bytes()).hexdigest()
    seeds=list(range(a.seed_start,a.seed_start+a.limit))
    root=a.output_dir.resolve() if a.output_dir else ROOT/'TestResults/V7FixedSeeds'/f'{model.stem}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S_%fZ}'
    root.mkdir(parents=True,exist_ok=False);episodes=[]
    print('Output:',root,flush=True)
    for seed in seeds:
        folder=root/f'seed_{seed}';folder.mkdir();channel=EngineConfigurationChannel()
        front_eta = (block.eta(seed) if block is not None else NEAR_TRAFFIC_ETAS[(seed-a.seed_start) % len(NEAR_TRAFFIC_ETAS)]) if a.near_traffic else None
        env_args = [f'--seed={seed}',f'--dataRoot={folder / "raw"}','-logFile',str(folder/'player.log')]
        if front_eta is not None:
            env_args += [f'--risk115-first-front-eta={front_eta}']
        env=UnityEnvironment(file_name=str(exe),base_port=a.port,seed=seed,no_graphics=True,timeout_wait=120,side_channels=[channel],
            additional_args=env_args)
        try:
            channel.set_configuration_parameters(time_scale=1,capture_frame_rate=50,target_frame_rate=-1)
            env.reset();names=list(env.behavior_specs)
            if len(names)!=1 or names[0].split('?')[0]!=a.behavior:raise ValueError('Wrong Unity behavior')
            name=names[0];spec=env.behavior_specs[name]
            if spec.observation_specs[0].shape!=(size,) or spec.action_spec.continuous_size!=8:raise ValueError('Wrong Unity observation/action schema')
            reward=0.;peak=0
            for step in range(10000):
                decisions,terminal=env.get_steps(name)
                if len(terminal):
                    reward+=float(terminal.reward.sum());break
                if len(decisions):
                    obs=decisions.obs[0]
                    if not np.isfinite(obs).all():raise ValueError('Nonfinite observations')
                    peak=max(peak,int((obs[:,presence]>.5).sum(axis=1).max()))
                    reward+=float(decisions.reward.sum())
                    actions=np.asarray(evaluator.run(['deterministic_continuous_actions'],{'obs_0':obs})[0],np.float32)
                    if actions.shape!=(len(decisions),8) or not np.isfinite(actions).all():raise ValueError('Invalid ONNX actions')
                    if a.neutral_hands:actions[:,2:]=np.array([-.15,.55,.1,.15,.55,.1],np.float32)
                    env.set_actions(name,ActionTuple(continuous=actions))
                env.step()
            else:raise TimeoutError('No terminal event within 10000 decisions; episode not counted')
        finally:env.close()
        metadata=[]
        for file in folder.rglob('metadata.json'):
            record=json.loads(file.read_text(encoding='utf-8-sig'))
            if record.get('outcome') in ('success','collision','timeout','fall','out_of_bounds'):metadata.append(record)
        if len(metadata)!=1:raise ValueError(f'Expected exactly one completed raw trial for seed {seed}; found {len(metadata)}')
        m=metadata[0]
        # Fresh process, first trial: ScenarioManager adds trial index 1.
        if m['random_seed']!=seed+1:raise ValueError(f'Unexpected Unity scenario seed {m["random_seed"]}; expected {seed+1}')
        result={'seed_argument':seed,'scenario_seed':m['random_seed'],'outcome':m['outcome'],
                'termination_reason':m.get('termination_reason'),
            'duration_seconds':m['duration_seconds'],'reward':reward,'decisions':step,'peak_visible_vehicles':peak,
            'vehicles_spawned':m.get('vehicles_spawned')}
        if front_eta is not None:
            v = m['vehicles'][0]
            actual = (v['spawn_distance'] - v['length_m'] / 2.) / v['speed_mps']
            if abs(actual - front_eta) > .005 or v['entry_route'] != 'Straight':
                raise ValueError(f'Near-traffic initial state mismatch: requested {front_eta}, got {actual} {v["entry_route"]}')
            result['first_vehicle_initial_front_eta_seconds'] = actual
        episodes.append(result);print(json.dumps(result),flush=True)
        (root/'progress.json').write_text(json.dumps(episodes,indent=2),encoding='utf-8')
    summary={'model':str(model),'model_sha256':digest,'environment':str(exe),'seed_arguments':seeds,
        'hand_targets':'fixed neutral visual targets' if a.neutral_hands else 'deterministic ONNX',
        'episodes':episodes,'outcomes':dict(Counter(e['outcome'] for e in episodes)),
        'success_rate':sum(e['outcome']=='success' for e in episodes)/len(episodes),
        'note':'One fresh process and identical seed argument per case. Scenario seed is recorded from Unity; traffic remains policy-reactive. Not training.'}
    if block is not None:
        summary['benchmark_block'] = a.benchmark_block
        summary['benchmark_variant'] = a.benchmark_variant
    (root/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(root),'outcomes':summary['outcomes'],'success_rate':summary['success_rate']},indent=2),flush=True)


if __name__=='__main__':main()
