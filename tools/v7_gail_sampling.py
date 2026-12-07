"""Train-only expert sampling for the Rear2 GAIL comparison."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from imitation_pipeline import sha256
from multivehicle_v7 import EGO_SIZE, MAX_VEHICLES, RISK_INDEX, RISK_SCHEMA, RISK_VEHICLE_SIZE
from v7_recovery_sampling import recovery_windows
from v7_short_yield import short_yield_masks

# Retain most of the original expert distribution. Bias each target separately;
# more waiting samples alone would favor standing still.
MIX = {'uniform': .65, 'wait': .14, 'start': .14, 'recovery': .07}


def runs(mask, times):
    cuts = np.r_[0, np.flatnonzero((mask[1:] != mask[:-1]) | (np.diff(times) > .060001)) + 1, len(mask)]
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if mask[a]]


def classify_trial(times, positions_x, actions, obs, speed_scale, *, paired_wait=False):
    if len(times) == 0 or np.any(np.diff(times) <= 0) or not np.isfinite(times).all():
        raise ValueError('Expected one chronological demonstration')
    speeds = np.minimum(1., np.linalg.norm(actions[:, :2], axis=1)) * speed_scale
    curb = (positions_x >= -5.6) & (positions_x <= -3.95)
    # Causal traffic context: nearby vehicle moving toward the agent, or
    # a valid current cross-now forecast with nontrivial risk.
    slots = obs[:, EGO_SIZE:RISK_INDEX-2].reshape(-1, MAX_VEHICLES, RISK_VEHICLE_SIZE)
    rel = slots[:, :, 1:3] * 100.
    vel = slots[:, :, 4:6] * 30.
    traffic = np.any((slots[:, :, 0] > .5) & (np.linalg.norm(rel, axis=2) <= 35.)
                     & (np.sum(rel * vel, axis=2) < -.5), axis=1)
    traffic |= (obs[:, RISK_INDEX+1] > .5) & (obs[:, RISK_INDEX] >= .25)
    wait = np.zeros(len(times), bool)
    start = np.zeros(len(times), bool)
    forward = actions[:, 0] * speed_scale >= .15
    go_bouts = [(a, b) for a, b in runs(forward, times) if times[b-1] - times[a] + .02 >= .2-1e-7]
    for a, b in runs(curb & (speeds <= .05), times):
        if times[b-1] - times[a] + .02 < .25-1e-7 or not traffic[a:b].any():
            continue
        if not paired_wait:
            wait[a:b] = traffic[a:b]
        for c, d in go_bouts:
            if c < b:
                continue
            if (times[c] - times[b-1] <= .8 and curb[c]
                    and np.all(np.diff(times[b-1:c+1]) <= .060001)):
                if paired_wait:
                    tail = (times[b-1] - times[a:b] <= 1.)
                    if not (tail & traffic[a:b]).any():
                        break
                    wait[a:b] = tail & traffic[a:b]
                start[c:d] = times[c:d] - times[c] <= .5
            break
    recovery, _ = recovery_windows(times, actions[:, 0])
    recovery &= ~(wait | start)
    return {'wait': wait, 'start': start, 'recovery': recovery}


def decision_masks(dataset, manifest, arrays, *, split='train', paired_wait=False, include_short_yield=False):
    dataset = Path(dataset)
    if (manifest['observation_schema'] != RISK_SCHEMA
            or manifest['synchronization_contract'] != 'v7_raw_same_decision_v1'):
        raise ValueError('Targeted GAIL requires the synchronized Risk115 contract')
    ids = arrays[split+'_file_ids']
    n = len(ids)
    masks = {name: np.zeros(n, dtype=bool) for name in MIX if name != 'uniform'}
    if include_short_yield:
        masks.update({name: np.zeros(n, dtype=bool)
                      for name in ('reverse', 'return', 'truck_reverse', 'truck_return')})
    raw_root = Path(manifest['source']).resolve() / 'raw'
    sync = json.loads((dataset/'synchronization.json').read_text(encoding='utf-8'))
    by_name = {r['name']: r for r in sync['files'] if r['split'] == split}
    for i, demo in enumerate(manifest['splits'][split]):
        rec = by_name[demo['name']]
        raw_path = (raw_root/rec['raw_trial']/'training_samples.csv').resolve()
        if not raw_path.is_relative_to(raw_root) or sha256(raw_path) != rec['raw_files_sha256']['training_samples.csv']:
            raise ValueError('Raw GAIL expert trial differs from verified synchronization')
        with raw_path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        selected = [rows[j] for j in rec['selected_rows']]
        indices = np.flatnonzero(ids == i)
        if len(indices) != len(selected) or len(indices) != demo['decisions'] or np.any(np.diff(indices) != 1):
            raise ValueError('Misaligned GAIL expert trial')
        obs, acts = arrays[split+'_obs'][indices], arrays[split+'_actions'][indices]
        raw_move = np.array([[r['action_velocity_x'], r['action_velocity_z']] for r in selected], np.float32)
        if not np.array_equal(raw_move, acts[:, :2]):
            raise ValueError('GAIL sampling requires synchronized actions')
        times = np.array([float(r['timestamp']) for r in selected])
        positions = np.array([float(r['position_x']) for r in selected])
        speed = manifest['speed_mapping']['forward_mps']
        masks_i = classify_trial(times, positions, acts, obs, speed, paired_wait=paired_wait)
        if include_short_yield:
            masks_i.update(short_yield_masks(times, positions, acts, obs, speed))
        for name, mask in masks_i.items():
            masks[name][indices] = mask
    return masks


def sampling_plan(dataset, manifest, arrays, *, targeted):
    ids = arrays['train_file_ids']
    n = len(ids)
    masks = decision_masks(dataset, manifest, arrays)
    prob = np.full(n, (MIX['uniform'] if targeted else 1.) / n, dtype=np.float64)
    for name, mask in masks.items():
        # Avoid promoting a tiny or single-trial corner case to an entire quota.
        if mask.sum() < 20 or len(np.unique(ids[mask])) < 3:
            raise ValueError('Not enough expert support for ' + name)
        if targeted:
            prob[mask] += MIX[name] / mask.sum()
    prob /= prob.sum()
    return prob, {
        'profile': 'v7_gail_traffic_transitions_v1' if targeted else 'uniform',
        'mix': MIX if targeted else {'uniform': 1.}, 'samples': n, 'train_demos': len(manifest['splits']['train']),
        'groups': {k: {'rows': int(m.sum()), 'demos': int(len(np.unique(ids[m]))),
                       'expected_fraction': float(prob[m].sum())} for k, m in masks.items()},
        'probability_sha256': hashlib.sha256(prob.astype('<f8').tobytes()).hexdigest(),
    }
