"""Versioned actor-only observation ablation, embedded in official ONNX exports.

Legacy contracts retain their original dimensions and actor masks. V6 uses a
42-value causal schema; its optional no-previous-action ablation masks only
indices 28/29. The current target action and same-frame ego motion are excluded
upstream in both variants.
"""
from __future__ import annotations

import numpy as np
from multivehicle_v7 import SIZE, FACING_SIZE, MODE, FACING_MODE, RISK_SIZE, RISK_MODE

BLOCKED_BY_MODE = {
    'full': (),
    'no_ego_feedback_v1': (6, 7, 9, 13, 14),
    'no_ego_feedback_v2': (4, 5, 6, 7, 9, 13, 14),
    'no_ego_hands32_v3': (4, 5, 6, 7, 9),
    'physical24_v5': (4, 5, 6, 7, 8, 9),
    'motion_history42_v6': (),
    'motion_history42_no_prev_action_v6': (28, 29),
    MODE: (),
    FACING_MODE: (),
    RISK_MODE: (),
}
MODES = tuple(BLOCKED_BY_MODE)
MOTION_HISTORY_MODES = ('motion_history42_v6', 'motion_history42_no_prev_action_v6')
MULTI_VEHICLE_MODES = (MODE,FACING_MODE,RISK_MODE)
MASK_KEY = 'imitation_observation_mask'
BLOCKED = (6, 7, 9, 13, 14)
FEATURES = {
    4: 'pedestrian_facing_x', 5: 'pedestrian_facing_z',
    6: 'pedestrian_velocity_x', 7: 'pedestrian_velocity_z',
    9: 'is_moving_backward', 13: 'vehicle_relative_velocity_x',
    14: 'vehicle_relative_velocity_z',
    28: 'previous_action_x', 29: 'previous_action_z',
}


def filter_spec(mode='full'):
    if mode not in MODES:
        raise ValueError('Unknown observation filter: '+str(mode))
    blocked = list(BLOCKED_BY_MODE[mode])
    return {'mode': mode, 'external_observations': RISK_SIZE if mode==RISK_MODE else FACING_SIZE if mode==FACING_MODE else SIZE if mode==MODE else 42 if mode in MOTION_HISTORY_MODES else 24 if mode=='physical24_v5' else 32 if mode=='no_ego_hands32_v3' else 25, 'masked_indices': blocked,
            'masked_features': [('elapsed_fraction' if i == 8 else FEATURES[i]) for i in blocked],
            'scope': 'Actor inputs only; labels, original recordings and Unity observations are unchanged.',
            'limitation': ('No TTC. Cross-now and wait-then-cross risk and coverage use current observations only; no alpha.' if mode==RISK_MODE else
                           'Adds current body facing only (indices 125/126); no HMD yaw, history or target action.' if mode==FACING_MODE else
                           'V7 has no explicit history channels; current measured ego velocity still enters closing speed/TTC. Facing for class metrics is auxiliary only, never an actor input.' if mode==MODE else
                          'V6 features are causal by construction; offline vehicle state is approximated from past raw samples.'
                           if mode in MOTION_HISTORY_MODES else
                           'TTC still contains motion context; facing is also retained in v1. This ablation is not a causal identification claim.')}


def actor_filter_spec(actor):
    return filter_spec(getattr(actor, 'imitation_observation_mode', 'full'))


def _mode_from_mask(mask):
    array = mask.detach().cpu().numpy()
    for mode in MODES[1:]:
        size=filter_spec(mode)['external_observations']
        expected = np.ones(size, np.float32); expected[list(BLOCKED_BY_MODE[mode])] = 0.
        if array.shape == (size,) and np.array_equal(array, expected):return mode
    raise ValueError('Unknown or corrupted checkpoint observation mask')


def install_actor_filter(actor, mode='full'):
    """One hook at the shared body covers BC, PPO sampling/stats, and ONNX forward.

    Registering the mask as a persistent buffer makes it non-trainable, device
    aware, checkpointed, and visible to the official exporter's traced graph.
    Never just mask the Python training arrays: that would not fix inference.
    """
    spec = filter_spec(mode)
    if hasattr(actor, MASK_KEY):
        if _mode_from_mask(getattr(actor, MASK_KEY)) != mode:
            raise ValueError('Cannot silently change the filter of an existing actor')
        return spec
    if mode == 'full':
        return spec
    from mlagents.torch_utils import torch
    device = next(actor.parameters()).device
    mask = torch.ones(spec['external_observations'], dtype=torch.float32, device=device)
    mask[spec['masked_indices']] = 0.
    actor.register_buffer(MASK_KEY, mask)
    actor.imitation_observation_mode = mode

    def filter_body_inputs(module, args):
        if not args or len(args[0]) != 1:
            raise ValueError('Expected exactly one vector observation stream')
        # No in-place edits: the critic/raw decision logs retain the original obs.
        filtered = [args[0][0] * getattr(actor, MASK_KEY)]
        return (filtered,) + args[1:]

    actor._imitation_filter_handle = actor.network_body.register_forward_pre_hook(filter_body_inputs)
    return spec


def install_checkpoint_filter(actor, policy_state):
    if MASK_KEY in policy_state:
        install_actor_filter(actor, _mode_from_mask(policy_state[MASK_KEY]))
    elif hasattr(actor, MASK_KEY):
        raise ValueError('Full-input checkpoint cannot load into a filtered actor')


def install_ppo_actor_filter(mode):
    """Process-local extension; never edits the installed ML-Agents package."""
    filter_spec(mode)
    from mlagents.trainers.ppo.trainer import PPOTrainer
    original = PPOTrainer.create_policy

    def create_policy(trainer, *args, **kwargs):
        policy = original(trainer, *args, **kwargs)
        install_actor_filter(policy.actor, mode)
        return policy

    PPOTrainer.create_policy = create_policy
    return lambda: setattr(PPOTrainer, 'create_policy', original)
