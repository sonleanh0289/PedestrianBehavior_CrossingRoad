"""Small movement-only BC updates on paired wait-to-start expert rows."""
import hashlib

import numpy as np
from mlagents.torch_utils import torch

from imitation_pipeline import imitation_loss, predict
from v7_gail_sampling import decision_masks

PROFILE = 'v7_bc_paired_wait_start_v1'
RECOVERY_PROFILE = 'v7_bc_short_yield_return_v1'
BC_STRENGTH = .1
ROWS_PER_GROUP = 64
MINIBATCHES = 4
RECOVERY_QUOTAS = {'wait': 24, 'start': 24, 'reverse': 30, 'truck_reverse': 10, 'return': 30, 'truck_return': 10}


def plan_wait_bc(dataset, manifest, arrays):
    masks = decision_masks(dataset, manifest, arrays, paired_wait=True)
    ids = arrays['train_file_ids']
    idx = {name: np.flatnonzero(masks[name]) for name in ('wait', 'start')}
    support = {name: {'rows': len(i), 'demos': len(np.unique(ids[i]))} for name, i in idx.items()}
    if any(s['rows'] < 20 or s['demos'] < 3 for s in support.values()) or np.intersect1d(idx['wait'], idx['start']).size:
        raise ValueError('Paired BC needs enough separate wait/start rows from verified training demos')
    digest = hashlib.sha256(np.concatenate([idx['wait'], [-1], idx['start']]).astype('<i8').tobytes()).hexdigest()
    return idx, {
        'profile': PROFILE, 'split': 'train', 'groups': support, 'indices_sha256': digest,
        'mix': {'wait': .5, 'start': .5}, 'movement_only': True, 'canonical_wait_action': [0., 0.],
        'max_wait_tail_seconds': 1., 'max_start_window_seconds': .5,
        'strength_relative_to_initial_ppo_lr': BC_STRENGTH, 'rows_per_group': ROWS_PER_GROUP,
        'minibatches_per_ppo_update': MINIBATCHES,
    }


def plan_recovery_bc(dataset, manifest, arrays):
    masks = decision_masks(dataset, manifest, arrays, paired_wait=True, include_short_yield=True)
    ids = arrays['train_file_ids']
    idx = {name:np.flatnonzero(masks[name]) for name in RECOVERY_QUOTAS}
    support = {k: {'rows': len(v), 'demos': len(np.unique(ids[v]))} for k, v in idx.items()}
    if any(s['rows'] < 20 or s['demos'] < 3 for s in support.values()):
        raise ValueError('Not enough verified train-only situations for the short-yield BC mix')
    if np.any((masks['reverse'] & masks['return']) | (masks['wait'] & masks['start'])):
        raise ValueError('Conflicting movement targets in BC selection')
    digest = hashlib.sha256(b''.join(np.r_[idx[k], -1].astype('<i8').tobytes() for k in RECOVERY_QUOTAS)).hexdigest()
    return idx, {
        'profile': RECOVERY_PROFILE, 'split': 'train', 'groups': support, 'indices_sha256': digest,
        'batch_quotas': RECOVERY_QUOTAS, 'movement_only': True, 'canonical_wait_action': [0., 0.],
        'movement_scope': 'paired near-curb retreat 0.10-1.30 m with approaching traffic, then first 0.5 s of forward recovery',
        'truck_hint': 'approaching observed vehicle at least 7.0 m long, within 35 m',
        'strength_relative_to_initial_ppo_lr': BC_STRENGTH, 'minibatches_per_ppo_update': MINIBATCHES,
    }


class WaitTransitionBC:
    def __init__(self, policy, arrays, rows, ppo_lr, seed, *, recovery=False):
        self.policy = policy
        self.obs = arrays['train_obs']
        self.actions = arrays['train_actions']
        self.rows = rows
        self.quotas = RECOVERY_QUOTAS if recovery else {'wait': ROWS_PER_GROUP, 'start': ROWS_PER_GROUP}
        self.stat_prefix = 'Recovery BC' if recovery else 'Wait BC'
        self.rng = np.random.default_rng(seed)
        self.optimizer = torch.optim.Adam(policy.actor.parameters(), lr=ppo_lr * BC_STRENGTH)
        self.updates = 0

    def minibatch(self):
        ids = np.concatenate([self.rng.choice(self.rows[k], n, replace=True) for k, n in self.quotas.items()])
        x, y = self.obs[ids], self.actions[ids].copy()
        # A demo speed within the existing stop threshold is a stop label.
        # Do not rewrite the dataset or the expert inputs used by GAIL.
        y[:self.quotas['wait'], :2] = 0.
        return x, y

    def update(self):
        device = next(self.policy.actor.parameters()).device
        errors = []
        for _ in range(MINIBATCHES):
            x, y = self.minibatch()
            obs = torch.as_tensor(x, device=device, dtype=torch.float32)
            actions = torch.as_tensor(y, device=device, dtype=torch.float32)
            weights = torch.ones(len(x), device=device)
            self.optimizer.zero_grad()
            loss, mse = imitation_loss(self.policy.actor, obs, actions, weights, hand_loss_weight=0.)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite movement BC loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.actor.parameters(), 1.)
            self.optimizer.step()
            errors.append(mse.detach().item())
        self.updates += 1
        return {f'{self.stat_prefix}/Movement MSE': float(np.mean(errors)),
                f'{self.stat_prefix}/Update Events': float(self.updates)}


def validation_stop(policy, arrays, speed_scale):
    def speed(actions):
        return np.linalg.norm(actions[:, :2], axis=1) * speed_scale
    expert_stops = speed(arrays['validation_actions']) <= .05
    pred = speed(predict(policy, arrays['validation_obs']))
    return {
        'human_stop_rows': int(expert_stops.sum()),
        'model_stop_on_human_stop': int((expert_stops & (pred <= .05)).sum()),
        'model_stop_on_other_rows': int((~expert_stops & (pred <= .05)).sum()),
        'median_mps_on_human_stop': float(np.median(pred[expert_stops])),
    }
