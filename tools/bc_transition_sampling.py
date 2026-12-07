"""Opt-in sampling ablation; never modifies observations, labels or split membership."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from imitation_pipeline import LABELS, circle_numpy, classify, sha256

PROFILE = 'transition_windows_v1'


def event_weights(times, labels):
    """One recording: stable >=100ms bouts, +/-200ms transitions, 500ms startup.

    Future labels locate offline training windows only; they never become inputs.
    Internal gaps >60ms cannot create a transition. Weights use max, not addition.
    """
    times = np.asarray(times, dtype=np.float64)
    labels = np.asarray(labels)
    if len(times) != len(labels) or not len(times) or not np.isfinite(times).all():
        raise ValueError('Invalid recording timestamps/labels')
    if np.any(np.diff(times) <= 0):
        raise ValueError('Recording timestamps must be strictly increasing')
    startup = times - times[0] <= .5 + 1e-8
    transition = np.zeros(len(times), dtype=bool)
    # Break bouts at missing source rows too, so a gap does not imply a switch.
    edges = np.r_[0, np.flatnonzero((labels[1:] != labels[:-1]) |
                                   (np.diff(times) > .060001)) + 1, len(times)]
    events = []
    for k in range(1, len(edges)-1):
        lo, at, hi = edges[k-1:k+2]
        if labels[at-1] == labels[at] or times[at]-times[at-1] > .060001:
            continue
        # Include a nominal 20ms final decision interval in each bout duration.
        if times[at-1]-times[lo]+.02 < .1-1e-8 or times[hi-1]-times[at]+.02 < .1-1e-8:
            continue
        transition |= np.abs(times-times[at]) <= .2+1e-8
        events.append({'time': float(times[at]), 'from': LABELS[int(labels[at-1])],
                       'to': LABELS[int(labels[at])]})
    weights = np.ones(len(times), dtype=np.float64)
    weights[startup | transition] = 4.
    weights[0] = 16.  # Real empty-history first frame only; no fabricated history.
    return weights, startup, transition, events


def build_plan(dataset, manifest, arrays):
    dataset = Path(dataset)
    if manifest.get('clock_contract') != 'float32_timestamp_binary64_cutoff_v1' or manifest['observations'] != 42:
        raise ValueError('Transition sampler requires the synchronized V3 42D dataset')
    sync = json.loads((dataset/'synchronization.json').read_text())
    reports = {r['name']: r for r in sync['files'] if r['split'] == 'train'}
    root = Path(__file__).resolve().parents[1]
    raw_root = (root/'vr_record_20261109_40demo/raw').resolve()
    ids = arrays['train_file_ids']
    labels = classify(arrays['train_obs'], arrays['train_actions'],
                      manifest['speed_mapping'], manifest['class_facing_indices'])
    weights = np.ones(len(ids), dtype=np.float64)
    startup = np.zeros(len(ids), dtype=bool)
    transition = np.zeros(len(ids), dtype=bool)
    cold = np.zeros(len(ids), dtype=bool)
    records = []
    for file_id, item in enumerate(manifest['splits']['train']):
        r = reports[item['name']]
        path = (raw_root/r['raw_trial']/'training_samples.csv').resolve()
        if not path.is_relative_to(raw_root) or sha256(path) != r['raw_hashes']['training_samples.csv']:
            raise ValueError('Raw training lineage changed')
        with path.open(newline='', encoding='utf-8-sig') as stream:
            raw = list(csv.DictReader(stream))
        dropped = {d['raw_row'] for d in r['dropped_rows']}
        rows = [i for i in range(r['first_raw_row'], len(raw)) if i not in dropped]
        indices = np.flatnonzero(ids == file_id)
        if len(indices) != len(rows) or len(indices) != item['decisions'] or np.any(np.diff(indices) != 1):
            raise ValueError('Train recording order/count mismatch')
        times = np.array([float(raw[i]['timestamp']) for i in rows])
        targets = np.array([[float(raw[i]['action_velocity_x']), float(raw[i]['action_velocity_z'])]
                            for i in rows], dtype=np.float32)
        if not np.array_equal(circle_numpy(targets), arrays['train_actions'][indices, :2]):
            raise ValueError('Raw movement labels no longer match prepared pairs')
        w, start, switch, events = event_weights(times, labels[indices])
        weights[indices], startup[indices], transition[indices] = w, start, switch
        cold[indices[0]] = True
        records.append({'name': item['name'], 'samples': len(indices),
                        'raw_training_sha256': r['raw_hashes']['training_samples.csv'],
                        'stable_transitions': len(events), 'events': events})
    probability = weights / weights.sum()
    summary = {'profile': PROFILE, 'split': 'train', 'samples': len(ids),
               'recordings': len(records), 'startup_seconds': .5, 'transition_half_window_seconds': .2,
               'minimum_bout_seconds': .1, 'window_weight': 4., 'cold_start_weight': 16.,
               'sampling': 'with replacement; same minibatch count/epochs as uniform reference',
               'class_loss_weights': 'unchanged; computed on original full training split',
               'dataset_fingerprint': manifest['fingerprint'], 'samples_sha256': manifest['samples_sha256'],
               'probability_sha256': hashlib.sha256(probability.astype('<f8').tobytes()).hexdigest(),
               'stable_transitions': sum(r['stable_transitions'] for r in records),
               'masks': {name: {'frames': int(mask.sum()), 'uniform_fraction': float(mask.mean()),
                                'expected_sample_fraction': float(probability[mask].sum())}
                         for name, mask in [('startup', startup), ('transition', transition), ('cold_start', cold)]},
               'expected_class_fractions': {name: float(probability[labels == i].sum())
                                            for i, name in enumerate(LABELS)},
               'records': records,
               'limitations': ['Offline training-window selection uses expert labels, not online inputs.',
                               'Same selected frames train both movement and hands; hand objective is unchanged.',
                               'This is a sampling hypothesis, not a guaranteed closed-loop improvement.']}
    return probability, {'startup': startup, 'transition': transition, 'cold_start': cold}, summary


def sampled_update(module):
    """Stock BC epoch/batch/LR schedule, replacing only which training rows are drawn."""
    from mlagents.trainers.buffer import AgentBuffer, BufferKey
    from mlagents.trainers.trajectory import ObsUtil
    from mlagents.trainers.torch_entities.utils import ModelUtils
    decay_lr = module.decay_learning_rate.get_value(module.policy.get_current_step())
    if module.current_lr <= 1e-10:
        return {'Losses/Pretraining Loss': 0.}
    obs, actions = module.transition_arrays
    possible = len(obs) // module.n_sequences
    maximum = module.samples_per_update // module.n_sequences
    batches = min(possible, maximum) if maximum else possible
    losses, selected = [], []
    for _ in range(module.num_epoch):
        draws = module.transition_rng.choice(len(obs), size=batches*module.n_sequences,
                                              replace=True, p=module.transition_probability)
        selected.append(draws)
        for indices in draws.reshape(batches, module.n_sequences):
            batch = AgentBuffer()
            batch[ObsUtil.get_name_at(0)].set(obs[indices])
            batch[BufferKey.CONTINUOUS_ACTION].set(actions[indices])
            if module.uses_auxiliary_class_facing:
                batch['imitation_class_label'].set(module.transition_labels[indices])
            losses.append(module._update_batch(batch, module.n_sequences)['loss'])
    ModelUtils.update_learning_rate(module.optimizer, decay_lr)
    module.current_lr = decay_lr
    module.has_updated = True
    selected = np.concatenate(selected)
    return {'Losses/Pretraining Loss': float(np.mean(losses)),
            'BC Sampling/Minibatches': len(losses),
            **{'BC Sampling/'+name+' fraction': float(mask[selected].mean())
               for name, mask in module.transition_masks.items()}}
