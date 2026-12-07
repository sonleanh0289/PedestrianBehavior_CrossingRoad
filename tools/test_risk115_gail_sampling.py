"""Compare the original actor and both sampling arms on matched Rear2 seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np

from imitation_pipeline import sha256
from learn_risk115_gail_then_ppo import BUDGET, GAIL_RUN, REAR2, RISK_GAIL_TRAIN, SAMPLING_BUDGET, SAMPLING_RUNS, WAIT_BC_RUN
from multivehicle_v7 import RISK_BEHAVIOR, RISK_SIZE
from test_v7_20_seeds import NEAR_TRAFFIC_ENV, deterministic_model
from v7_gail_sampling import classify_trial
from v7_short_yield import short_yield_masks


def rollout_metrics(folder):
    def read(path):
        return json.loads(path.read_text(encoding='utf-8-sig'))

    summary = read(folder/'summary.json')
    trials = []
    for episode in summary['episodes']:
        seed = episode['scenario_seed']
        raw = folder/f"seed_{episode['seed_argument']}"
        [meta] = [f for f in raw.rglob('metadata.json') if read(f)['random_seed'] == seed]
        metadata = read(meta)
        with meta.with_name('training_samples.csv').open(encoding='utf-8-sig', newline='') as stream:
            data = list(csv.DictReader(stream))
        # A newly initialized player can have duplicate records at timer=0.
        by_time = {float(r['timestamp']):r for r in data}
        times = np.array(sorted(by_time))
        rows = [by_time[t] for t in times]
        xs = np.array([float(r['position_x']) for r in rows])
        actions = np.array([[r['action_velocity_x'], r['action_velocity_z']] for r in rows], np.float32)
        obs = np.array([[r[f'obs_{i:02}'] for i in range(RISK_SIZE)] for r in rows], np.float32)
        speed = 4.5 * np.minimum(1., np.linalg.norm(actions, axis=1))
        masks = classify_trial(times, xs, actions, obs, 4.5)
        retreat = short_yield_masks(times, xs, actions, obs, 4.5)
        entries = times[xs >= -4.]
        first = metadata['vehicles'][0]
        front_eta = episode.get('first_vehicle_initial_front_eta_seconds')
        eta = metadata['estimated_arrival_seconds'] if front_eta is None else front_eta
        trial = {
            'scenario_seed': seed, 'outcome': episode['outcome'], 'max_retreat_m': float(xs[0]-xs.min()),
            'traffic_wait': bool(masks['wait'].any()), 'go_after_wait': bool(masks['start'].any()),
            'short_retreat_then_return': bool(retreat['return'].any()),
            'short_retreat_then_return_with_truck': bool(retreat['truck_return'].any()),
            'commanded_speed_median_mps': float(np.median(speed)), 'running_share': float((speed > 2.21).mean()),
            'road_entry_seconds': float(entries[0]) if len(entries) else None,
            'first_vehicle': {'route': first['entry_route'], 'spawn_m': first['spawn_distance'],
                              'speed_mps': first['speed_mps'], 'estimated_arrival_seconds': eta,
                              'type': first['vehicle_type'], 'response': first['response_profile']},
        }
        if front_eta is not None:
            with meta.with_name('vehicles.csv').open(encoding='utf-8-sig', newline='') as stream:
                z = [(float(row['timestamp']), float(row['position_z'])) for row in csv.DictReader(stream)
                     if row['vehicle_id'] == first['vehicle_id']]
            half = first['length_m'] / 2.
            front = next((t for t, center in z if center <= half), None)
            rear = next((t for t, center in z if center <= -half), None)
            entry = trial['road_entry_seconds']
            trial.update(first_front_observed_seconds=front, first_rear_observed_seconds=rear,
                         entered_after_first_cleared=entry is not None and rear is not None and entry >= rear,
                         entered_before_first_clear=entry is not None and (rear is None or entry < rear),
                         sustained_stop_then_cross=bool(masks['start'].any()) and episode['outcome'] == 'success')
        trials.append(trial)
    values = [r['road_entry_seconds'] for r in trials if r['road_entry_seconds'] is not None]
    # Relative ETA bands in the unchanged build, not a new close-spawn test.
    bands = {}
    for name, group in (
        ('eta_at_most_5s', [r for r in trials if r['first_vehicle']['estimated_arrival_seconds'] <= 5.]),
        ('eta_over_5s', [r for r in trials if r['first_vehicle']['estimated_arrival_seconds'] > 5.]),
    ):
        bands[name] = {'episodes': len(group), 'traffic_wait': sum(r['traffic_wait'] for r in group),
                       'go_after_wait': sum(r['go_after_wait'] for r in group),
                       'success': sum(r['outcome'] == 'success' for r in group),
                       'collision': sum(r['outcome'] == 'collision' for r in group)}
    report = {
        'model': summary['model'], 'environment': summary['environment'], 'outcomes': summary['outcomes'],
        'episodes': len(trials), 'retreated_over_2m': sum(r['max_retreat_m'] > 2. for r in trials),
        'traffic_wait': sum(r['traffic_wait'] for r in trials), 'go_after_wait': sum(r['go_after_wait'] for r in trials),
        'short_retreat_then_return': sum(r['short_retreat_then_return'] for r in trials),
        'short_retreat_then_return_with_truck': sum(r['short_retreat_then_return_with_truck'] for r in trials),
        'median_road_entry_seconds': statistics.median(values) if values else None,
        'vehicle_eta_bands': bands, 'trials': trials,
    }
    if trials and 'entered_after_first_cleared' in trials[0]:
        report['near_traffic'] = {k: sum(row[k] for row in trials) for k in (
            'entered_after_first_cleared', 'entered_before_first_clear', 'sustained_stop_then_cross',
        )}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed-start', type=int, choices=(31001, 71001))
    p.add_argument('--limit', type=int, default=20, choices=range(1, 21), help='Smaller only for a smoke test')
    p.add_argument('--wait-bc', action='store_true', help='Compare Targeted before and after adding paired wait/start BC')
    p.add_argument('--near-traffic', action='store_true', help='Use the dedicated holdout with first car initially 0.65–2.00 s from the crossing')
    args = p.parse_args()
    if args.near_traffic and not args.wait_bc:
        p.error('--near-traffic is intended for the targeted vs wait-BC comparison')
    if args.seed_start is None:
        args.seed_start = 71001 if args.near_traffic else 31001
    names = {'targeted': SAMPLING_RUNS['targeted'], 'wait_bc': WAIT_BC_RUN} if args.wait_bc else {'source': GAIL_RUN, **SAMPLING_RUNS}
    models = {label: Path('results')/name/(RISK_BEHAVIOR+'.onnx') for label, name in names.items()}
    receipts = {}
    for arm, model in models.items():
        if not model.is_file():
            raise FileNotFoundError(f'Finish training all comparison arms first: {model}')
        record = json.loads(model.with_name('phase_pipeline.json').read_text(encoding='utf-8'))
        needed = BUDGET if arm == 'source' else SAMPLING_BUDGET
        if (record['run_id'] != model.parent.name or record['configured_steps'] != needed
                or record['environment_steps'] < needed or record['training_reward'] != 'gail'
                or record.get('sampling_arm') != (None if arm == 'source' else 'targeted' if arm == 'wait_bc' else arm)
                or bool(record.get('wait_transition_bc')) != (arm == 'wait_bc')
                or (arm == 'wait_bc' and record.get('wait_bc_updates', 0) <= 0)
                or sha256(model) != record['export']['sha256']):
            raise ValueError(f'Expected the final verified GAIL checkpoint for {arm}')
        receipts[arm] = record
    baseline = 'targeted' if args.wait_bc else 'source'
    ref = receipts[baseline]
    comparisons = set(models) - {baseline}
    for arm in comparisons:
        record = receipts[arm]
        if (record['initializer_sha256'] != ref['checkpoint_sha256']
                or record['dataset_fingerprint'] != ref['dataset_fingerprint']
                or record['unity_build_sha256'] != ref['unity_build_sha256']):
            raise ValueError('Comparison arms did not start from the same verified policy and build')
    with np.load(RISK_GAIL_TRAIN.parent/'samples.npz', allow_pickle=False) as data:
        demo_actions, demo_obs = data['validation_actions'], data['validation_obs']
    is_stop = np.linalg.norm(demo_actions[:, :2], axis=1) * 4.5 <= .05
    build = NEAR_TRAFFIC_ENV if args.near_traffic else REAR2
    if not build.is_file():
        raise FileNotFoundError(build)
    output = 'Risk115NearTraffic' if args.near_traffic else 'Rear2GAILWaitBC' if args.wait_bc else 'Rear2GAILSampling'
    root = Path('TestResults') / output / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    root.mkdir(parents=True, exist_ok=False)
    comparison = {}

    def run_arm(i, arm, model):
        report = root/arm
        subprocess.run([sys.executable, 'tools/test_v7_20_seeds.py', '--behavior', RISK_BEHAVIOR, '--model', str(model),
                        '--env', str(build), '--port', str(5596+i), '--seed-start', str(args.seed_start),
                        '--limit', str(args.limit), '--output-dir', str(report)]
                       + (['--near-traffic'] if args.near_traffic else []), check=True)
        metrics = rollout_metrics(report)
        pred = deterministic_model(model, RISK_SIZE).run(['deterministic_continuous_actions'], {'obs_0': demo_obs})[0]
        predicted_stop = np.linalg.norm(pred[:, :2], axis=1) * 4.5 <= .05
        metrics['validation_stop_actions'] = {
            'human_stop_rows': int(is_stop.sum()),
            'model_stop_on_human_stop': int((predicted_stop & is_stop).sum()),
            'model_stop_on_other_rows': int((predicted_stop & ~is_stop).sum()),
        }
        return metrics

    if args.near_traffic:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {arm: pool.submit(run_arm, i, arm, model) for i, (arm, model) in enumerate(models.items())}
            comparison = {arm: job.result() for arm, job in jobs.items()}
    else:
        comparison = {arm: run_arm(0, arm, model) for arm, model in models.items()}
    def signature(arm):
        return [(r['scenario_seed'], r['first_vehicle']) for r in comparison[arm]['trials']]
    if any(signature(arm) != signature(baseline) for arm in comparisons):
        raise ValueError('Initial vehicle conditions differ across the paired arms')
    (root/'comparison.json').write_text(json.dumps(comparison, indent=2), encoding='utf-8')
    print('Comparison:', root/'comparison.json', flush=True)


if __name__ == '__main__':
    main()
