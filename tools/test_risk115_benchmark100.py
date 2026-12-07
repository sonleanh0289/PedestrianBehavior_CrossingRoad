"""Run one Risk115 ONNX through the fixed Common100 crossing benchmark."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

from imitation_pipeline import sha256
from multivehicle_v7 import RISK_BEHAVIOR, RISK_MODE, RISK_SIZE
from risk115_benchmark_suite import BLOCKS, NEAR_TRAFFIC_ETAS, SUITE_ID
from test_risk115_gail_sampling import rollout_metrics
from test_v7_20_seeds import RISK115_BENCHMARK_BUILDS, ROOT, deterministic_model

BASELINE = ROOT/'Baselines/Risk115_GAIL_WaitBC100k'/f'{RISK_BEHAVIOR}.onnx'
SIDEWALK_200K = ROOT/'results/vr_v7_risk115_sidewalk_bc200k_01'/f'{RISK_BEHAVIOR}.onnx'
OUTCOMES = ('success', 'collision', 'out_of_bounds', 'timeout', 'fall')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def build_receipt(exe):
    data = exe.parent/(exe.stem+'_Data')
    files = [exe, data/'level0', data/'resources.assets', data/'Managed/HumanCrossing.Runtime.dll']
    missing = [f for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f'Benchmark build is missing: {missing[0]}')
    return {f.name: sha256(f) for f in files}


def outcome_summary(rows):
    outcomes = Counter(r['outcome'] for r in rows)
    if not set(outcomes) <= set(OUTCOMES):
        raise ValueError('Unexpected terminal outcome')
    winning = [r['duration_seconds'] for r in rows if r['outcome'] == 'success']
    return {
        'episodes': len(rows), 'success_rate': outcomes['success']/len(rows) if rows else None,
        'outcomes': {k:outcomes[k] for k in OUTCOMES},
        'traffic_wait': sum(r['traffic_wait'] for r in rows),
        'wait_then_go': sum(r['go_after_wait'] for r in rows),
        'retreated_over_2m': sum(r['max_retreat_m'] > 2. for r in rows),
        'short_retreat_then_return': sum(r.get('short_retreat_then_return', False) for r in rows),
        'short_retreat_then_return_with_truck': sum(r.get('short_retreat_then_return_with_truck', False) for r in rows),
        'median_success_duration_s': statistics.median(winning) if winning else None,
    }


def checked_rows(path, name, exe, model_hash, count, variant='original'):
    block = BLOCKS[name]
    plan = list(block.seeds())[:count]
    original = read(path/'summary.json')
    if (original['benchmark_block'] != name or original['model_sha256'] != model_hash
            or original.get('benchmark_variant', 'original') != variant
            or Path(original['environment']).resolve() != exe.resolve() or original['seed_arguments'] != plan):
        raise ValueError(f'Wrong model, build or seed set for {name}')
    episodes = original['episodes']
    metrics = rollout_metrics(path)['trials']
    rows = []
    for seed, e, m in zip(plan, episodes, metrics, strict=True):
        eta = block.eta(seed)
        observed = e.get('first_vehicle_initial_front_eta_seconds')
        if (e['seed_argument'] != seed or e['scenario_seed'] != seed+1 or m['scenario_seed'] != seed+1
                or (eta is None and observed is not None)
                or (eta is not None and (observed is None or abs(eta-observed) > .005))):
            raise ValueError(f'Wrong actual initial conditions for {name}, seed {seed}')
        v = m['first_vehicle']
        rows.append({
            'block': name, 'traffic': 'near' if block.near else 'normal',
            'seed_argument': seed, 'scenario_seed': seed+1, 'expected_front_eta_s': eta,
            'first_vehicle_type': v['type'], 'first_vehicle_response': v['response'],
            'first_vehicle_route': v['route'], 'first_vehicle_speed_mps': v['speed_mps'],
            'first_vehicle_spawn_m': v['spawn_m'], 'first_vehicle_initial_eta_s': v['estimated_arrival_seconds'],
            **{k:e[k] for k in ('outcome','termination_reason','duration_seconds','reward','vehicles_spawned')},
            **{k:m[k] for k in ('traffic_wait','go_after_wait','max_retreat_m','commanded_speed_median_mps',
                               'running_share','road_entry_seconds','short_retreat_then_return',
                               'short_retreat_then_return_with_truck')},
            'first_rear_observed_seconds': m.get('first_rear_observed_seconds'),
            'entered_after_first_cleared': m.get('entered_after_first_cleared'),
        })
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', nargs='?', type=Path, help='Risk115 ONNX; default is wait-BC baseline, or Sidewalk 200k with --facing-recovery')
    p.add_argument('--facing-recovery', action='store_true', help='Run the separate Facing Recovery evaluator with zero minimum move')
    p.add_argument('--check-only', action='store_true', help='Validate ONNX, builds and the frozen plan without running episodes')
    p.add_argument('--smoke', action='store_true', help='Run two diagnostic episodes only; not a benchmark result')
    args = p.parse_args()
    variant = 'facing_recovery' if args.facing_recovery else 'original'
    model = (args.model or (SIDEWALK_200K if args.facing_recovery else BASELINE)).resolve()
    if not model.is_file() or model.suffix.lower() != '.onnx':
        p.error(f'Expected a Risk115 ONNX file: {model}')
    model_hash = sha256(model)
    if model == BASELINE.resolve() and model_hash != read(BASELINE.with_name('phase_pipeline.json'))['export']['sha256']:
        raise ValueError('Archived baseline has changed')
    if model == SIDEWALK_200K.resolve() and model_hash != read(SIDEWALK_200K.with_name('sidewalk_bc_pipeline.json'))['export']['sha256']:
        raise ValueError('Sidewalk 200k ONNX does not match the final training receipt')
    deterministic_model(model, RISK_SIZE)
    build_paths = RISK115_BENCHMARK_BUILDS[variant]
    builds = {k:build_receipt(v) for k, v in build_paths.items()}
    cases = [{'block': name, 'seed_argument': seed, 'scenario_seed': seed+1, 'front_eta_s': block.eta(seed)}
             for name, block in BLOCKS.items() for seed in block.seeds()]
    if len(cases) != 100 or len({c['scenario_seed'] for c in cases}) != 100:
        raise ValueError('Common100 case bank must contain 100 distinct Unity seeds')
    suite = {'id': SUITE_ID, 'observation_filter': RISK_MODE, 'build_sha256': builds, 'cases': cases}
    if variant != 'original':
        suite['evaluation_variant'] = variant
    suite_hash = hashlib.sha256(json.dumps(suite, sort_keys=True).encode()).hexdigest()
    print(f'{SUITE_ID}: 60 normal + 40 near; variant={variant}; model={model}; suite SHA-256={suite_hash}', flush=True)
    if args.check_only:
        print('PREFLIGHT_OK: Unity not started.', flush=True)
        return
    selected = ('normal_a', 'near_a') if args.smoke else tuple(BLOCKS)
    key = 'Risk115Benchmark100Smoke' if args.smoke else 'Risk115Benchmark100'
    root = ROOT/'TestResults'/key/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    root.mkdir(parents=True, exist_ok=False)
    (root/'suite.json').write_text(json.dumps(suite, indent=2), encoding='utf-8')

    def run(i, name):
        block = BLOCKS[name]
        exe = build_paths['near' if block.near else 'normal']
        report = root/name
        n = 1 if args.smoke else block.count
        subprocess.run([sys.executable, str(ROOT/'tools/test_v7_20_seeds.py'), '--behavior', RISK_BEHAVIOR,
                        '--model', str(model), '--env', str(exe), '--port', str(5610+i), '--benchmark-block', name,
                        '--benchmark-variant', variant,
                        '--output-dir', str(report), '--limit', str(n)], cwd=ROOT, check=True)
        return checked_rows(report, name, exe, model_hash, n, variant)

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(run, i, name) for i, name in enumerate(selected)]
        rows = [row for task in pending for row in task.result()]
    if len(rows) != (2 if args.smoke else 100) or len({r['scenario_seed'] for r in rows}) != len(rows):
        raise ValueError('Incomplete benchmark; partial logs are retained, no valid result was written')
    with (root/'episodes.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        'suite_id': SUITE_ID, 'suite_sha256': suite_hash, 'smoke': args.smoke, 'model': str(model),
        'model_sha256': model_hash, 'overall': outcome_summary(rows),
        'by_traffic': {k:outcome_summary([r for r in rows if r['traffic']==k]) for k in build_paths},
        'near_by_eta_s': {str(eta):outcome_summary([r for r in rows if r['expected_front_eta_s']==eta])
                          for eta in NEAR_TRAFFIC_ETAS},
    }
    if variant != 'original':
        result['evaluation_variant'] = variant
    (root/'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'summary':str(root/'summary.json'), 'overall':result['overall']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
