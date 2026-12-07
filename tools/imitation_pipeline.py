"""Shared, version-checked imitation helpers. Unity actions, not latent Gaussian means."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

LABELS = ('wait', 'walk', 'run', 'backward')
BEHAVIOR = 'PedestrianContinuous'
SPEEDS = {'forward_mps': 4.5, 'backward_mps': 1.6, 'walk_threshold_mps': 2.21,
          'stop_threshold_mps': .05}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(records):
    return hashlib.sha256(json.dumps(records, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def classify(obs, actions, speed_mapping=None, facing_indices=(4,5), facings=None):
    """Same straight velocity/facing convention as PlayerController/LocomotionResolver."""
    actions = actions[:, :2]  # Optional hand targets are not locomotion.
    speeds = SPEEDS if speed_mapping is None else speed_mapping
    magnitude = np.minimum(1., np.linalg.norm(actions, axis=1))
    if facings is None:
        if facing_indices is None: raise ValueError('This schema requires auxiliary facing for class metrics, not actor inputs')
        facings=obs[:,list(facing_indices)]
    backward = np.sum(actions * facings, axis=1) < -.001
    speed = magnitude * np.where(backward, speeds['backward_mps'], speeds['forward_mps'])
    result = np.full(len(actions), 1, dtype=np.int64)
    result[speed > speeds['walk_threshold_mps']] = 2
    result[backward] = 3
    result[speed <= speeds['stop_threshold_mps']] = 0
    return result


def circle_numpy(actions):
    result = actions.copy()
    result[:, :2] /= np.maximum(1., np.linalg.norm(result[:, :2], axis=1, keepdims=True))
    return result


def class_weights(labels):
    counts = np.bincount(labels, minlength=4).astype(float)
    # Moderate balancing, not forced equal action frequencies.
    weights = np.minimum(4., np.sqrt(len(labels) / np.maximum(1., 4 * counts)))
    weights /= np.mean(weights[labels])
    return weights.astype(np.float32)


def metrics(obs, target, predicted, file_ids=None, speed_mapping=None, facing_indices=(4,5), facings=None):
    hand_metrics = {}
    if target.shape[1] == 8:
        error_m = 2. * (predicted[:, 2:] - target[:, 2:]).reshape(-1, 2, 3)
        distances = np.linalg.norm(error_m, axis=2)
        hand_metrics = {'left_hand_mean_distance_m': float(distances[:, 0].mean()),
                        'right_hand_mean_distance_m': float(distances[:, 1].mean())}
        target, predicted = target[:, :2], predicted[:, :2]
    actual_labels = classify(obs, target, speed_mapping, facing_indices, facings)
    predicted_labels = classify(obs, predicted, speed_mapping, facing_indices, facings)
    squared = np.mean((predicted-target)**2, axis=1)
    confusion = np.zeros((4, 4), dtype=np.int64)
    np.add.at(confusion, (actual_labels, predicted_labels), 1)
    by_class, selection = {}, []
    for index, name in enumerate(LABELS):
        mask = actual_labels == index
        count = int(mask.sum())
        mse = float(squared[mask].mean()) if count else None
        by_class[name] = {'samples': count, 'action_mse': mse,
                          'recall': float((predicted_labels[mask] == index).mean()) if count else None}
        if count >= 20:
            selection.append(mse)
    per_trial = []
    if file_ids is not None:
        for file_id in np.unique(file_ids):
            per_trial.append(float(squared[file_ids == file_id].mean()))
    return {**hand_metrics, 'samples': len(target), 'action_mse': float(squared.mean()),
            'action_mae': float(np.abs(predicted-target).mean()),
            'directional_action_agreement': float((actual_labels == predicted_labels).mean()),
            'selection_macro_mse': float(np.mean(selection)) if selection else float(squared.mean()),
            'selection_note': 'Mean class MSE for classes with >=20 samples; rare/absent classes still reported, not zero-filled.',
            'mean_trial_action_mse': float(np.mean(per_trial)) if per_trial else None,
            'per_class': by_class, 'confusion_true_rows_predicted_columns': confusion.tolist(),
            'predicted_action_counts': {name: int((predicted_labels == i).sum()) for i,name in enumerate(LABELS)}}


def load_dataset(folder):
    folder = Path(folder)
    manifest = json.loads((folder/'manifest.json').read_text())
    size=manifest['observations']
    v5 = (size == 24 and manifest.get('observation_schema') == 'physical24_hands8_v5') or (size==42 and manifest.get('observation_schema')=='motion_history42_v6')
    from multivehicle_v7 import CONTRACTS, FACING_SCHEMA, RISK_SCHEMA, RISK_FACING_INDEX, RISK_INDEX
    schema=manifest.get('observation_schema')
    v7 = any((size,schema)==(width,schema_id) for width,schema_id,_ in CONTRACTS.values())
    valid_schema=size==25 or (size==32 and manifest.get('observation_schema')=='vehicle_hands32_v3') or v5 or v7
    if manifest['schema_version'] != 1 or not valid_schema or manifest['actions'] != (8 if v5 or v7 else 2):
        raise ValueError('Unsupported imitation dataset schema')
    if sha256(folder/'samples.npz') != manifest['samples_sha256']:
        raise ValueError('Dataset samples changed after preparation')
    if fingerprint(manifest['splits']) != manifest['fingerprint']:
        raise ValueError('Dataset manifest fingerprint changed')
    seen = set()
    for split in ('train', 'validation', 'test'):
        for item in manifest['splits'][split]:
            if item['sha256'] in seen:
                raise ValueError('Duplicate recording across prepared subsets')
            seen.add(item['sha256'])
            if sha256(folder/split/item['name']) != item['sha256']:
                raise ValueError('Demo copy changed: '+item['name'])
    with np.load(folder/'samples.npz', allow_pickle=False) as source:
        arrays = {k: source[k] for k in source.files}
    for split in ('train', 'validation', 'test'):
        x, y = arrays[split+'_obs'], arrays[split+'_actions']
        if x.shape != (manifest['sample_counts'][split], size) or y.shape != (len(x), manifest['actions']):
            raise ValueError('Prepared sample dimensions changed: '+split)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Nonfinite prepared samples: '+split)
        if v7:
            facing=arrays[split+'_facings']
            if facing.shape!=(len(x),2) or not np.isfinite(facing).all():raise ValueError('Invalid auxiliary class facing')
            if manifest.get('class_facing_indices') is not None:raise ValueError('V7 class metrics use explicit facing arrays')
            if schema==FACING_SCHEMA and (not np.array_equal(x[:,125:],facing) or
                    not np.allclose(np.linalg.norm(facing,axis=1),1,rtol=0,atol=2e-6)):
                raise ValueError('127D facing must match the unit vector from the same raw sample')
            if schema==RISK_SCHEMA:
                from v7_forecast_risk import CONTRACT
                if (manifest.get('forecast_risk_contract')!=CONTRACT or
                    not np.array_equal(x[:,RISK_FACING_INDEX:RISK_INDEX],facing) or
                    not np.allclose(np.linalg.norm(facing,axis=1),1,rtol=0,atol=2e-6) or
                    np.any((x[:,RISK_INDEX:]<0) | (x[:,RISK_INDEX:]>1)) or
                    not np.isin(x[:,RISK_INDEX+1::2],(0,1)).all()):
                    raise ValueError('Invalid Risk115 score, coverage or facing contract')
            if manifest.get('synchronization_contract')!='v7_raw_same_decision_v1':raise ValueError('Unverified V7 label timing')
    return manifest, arrays


def make_policy(dataset, seed, device='cpu', observation_filter='full', *, num_layers=2):
    from mlagents.torch_utils import torch, set_torch_config
    from mlagents.trainers.settings import NetworkSettings, TorchSettings
    from mlagents.trainers.policy.torch_policy import TorchPolicy
    from mlagents.trainers.torch_entities.networks import SimpleActor
    from mlagents.trainers.demo_loader import load_demonstration
    set_torch_config(TorchSettings(device=device))
    torch.set_default_device(device)
    torch.manual_seed(seed)
    manifest = json.loads((Path(dataset)/'manifest.json').read_text())
    first = manifest['splits']['train'][0]['name']
    spec, _, _ = load_demonstration(str(Path(dataset)/'train'/first))
    network = NetworkSettings(hidden_units=128, num_layers=num_layers, normalize=False)
    policy = TorchPolicy(seed, spec, network, SimpleActor,
                         {'conditional_sigma': False, 'tanh_squash': False})
    policy.imitation_speed_mapping = manifest.get('speed_mapping', SPEEDS)
    policy.imitation_class_facing_indices = manifest.get('class_facing_indices',(4,5))
    from imitation_feedback import install_actor_filter
    install_actor_filter(policy.actor, observation_filter)
    return policy


def env_actions(actor, observations):
    """Mirror ActionModel.get_action_out /3, then PedestrianAgent's circle clamp."""
    from mlagents.torch_utils import torch
    if actor.memory_size:
        raise ValueError('This baseline is feed-forward, not recurrent')
    encoding, _ = actor.network_body([observations], memories=None, sequence_length=1)
    distribution = actor.action_model._continuous_distribution(encoding)
    latent_mean = distribution.deterministic_sample()
    if not actor.action_model.clip_action:
        raise ValueError('Expected PPO unsquashed actor with Unity clip/divide-by-three mapping')
    boxed = torch.clamp(latent_mean, -3., 3.) / 3.
    movement = boxed[:, :2] / torch.clamp(torch.linalg.vector_norm(boxed[:, :2], dim=1, keepdim=True), min=1.)
    circle = torch.cat((movement, boxed[:, 2:]), dim=1)
    return circle, latent_mean / 3.


def imitation_loss(actor, obs, actions, weights, *, hand_loss_weight=.5):
    from mlagents.torch_utils import torch
    if not np.isfinite(hand_loss_weight) or hand_loss_weight < 0:raise ValueError('Invalid hand loss weight')
    applied, unboxed = env_actions(actor, obs)
    if actions.shape[1] == 8:
        movement = (applied[:, :2] - actions[:, :2]).square().mean(dim=1)
        movement_recovery = (unboxed[:, :2] - actions[:, :2]).square().mean(dim=1)
        movement_loss=(weights * (movement + .01 * movement_recovery)).mean()
        if hand_loss_weight == 0:
            return movement_loss, movement.mean()
        hand = (applied[:, 2:] - actions[:, 2:]).square().mean()
        hand_recovery = (unboxed[:, 2:] - actions[:, 2:]).square().mean()
        return movement_loss + hand_loss_weight * (hand + .01 * hand_recovery), movement.mean()
    mse = torch.mean((applied-actions)**2, dim=1)
    # Small recovery term avoids dead gradients for accidentally saturated means.
    recovery = torch.mean((unboxed-actions)**2, dim=1)
    return torch.mean(weights * (mse + .01*recovery)), torch.mean(mse)


def predict(policy, obs, batch_size=2048):
    from mlagents.torch_utils import torch
    device = next(policy.actor.parameters()).device
    was_training = policy.actor.training
    policy.actor.eval()
    result = []
    with torch.no_grad():
        for start in range(0, len(obs), batch_size):
            data = torch.as_tensor(obs[start:start+batch_size], dtype=torch.float32, device=device)
            applied, _ = env_actions(policy.actor, data)
            result.append(applied.detach().cpu().numpy())
    policy.actor.train(was_training)
    return np.concatenate(result)


def evaluate(policy, arrays, split):
    predicted = predict(policy, arrays[split+'_obs'])
    return metrics(arrays[split+'_obs'], arrays[split+'_actions'], predicted, arrays[split+'_file_ids'],
                   getattr(policy,'imitation_speed_mapping',None),getattr(policy,'imitation_class_facing_indices',(4,5)),
                   arrays.get(split+'_facings'))


def save_warm_start(policy, directory):
    from mlagents.torch_utils import torch
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    policy.set_step(0)  # Offline epochs are NOT Unity environment training steps.
    torch.save({name: module.state_dict() for name,module in policy.get_modules().items()}, directory/'checkpoint.pt')


def load_warm_start(policy, path):
    from mlagents.torch_utils import torch
    saved = torch.load(path, map_location=next(policy.actor.parameters()).device, weights_only=True)
    from imitation_feedback import install_checkpoint_filter
    install_checkpoint_filter(policy.actor, saved['Policy'])
    policy.actor.load_state_dict(saved['Policy'], strict=True)
    policy.set_step(0)


def export_and_verify(policy, output_prefix, obs):
    """Use official ML-Agents exporter; verify deterministic ONNX numerically on CPU."""
    from mlagents.trainers.torch_entities.model_serialization import ModelSerializer
    output_prefix = str(output_prefix)
    ModelSerializer(policy).export_policy_model(output_prefix)
    return verify_export(policy, output_prefix+'.onnx', obs[:32])


def verify_export(policy, model_path, obs):
    """Read-only parity check for an existing deterministic ONNX export."""
    import copy
    import onnx
    from onnx.reference import ReferenceEvaluator

    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)
    # Prune the unused stochastic output graph; avoid comparing random draws.
    graph = copy.deepcopy(model)
    output_name = 'deterministic_continuous_actions'
    needed = {output_name}; nodes = []
    for node in reversed(graph.graph.node):
        if any(name in needed for name in node.output):
            nodes.append(node); needed.update(node.input)
    del graph.graph.node[:]; graph.graph.node.extend(reversed(nodes))
    outputs = [x for x in graph.graph.output if x.name == output_name]
    del graph.graph.output[:]; graph.graph.output.extend(outputs)
    inputs = [x for x in graph.graph.input if x.name in needed]
    del graph.graph.input[:]; graph.graph.input.extend(inputs)
    onnx.checker.check_model(graph)
    sample = np.asarray(obs, dtype=np.float32)
    exported = ReferenceEvaluator(graph).run([output_name], {'obs_0':sample})[0]
    expected = predict(policy, sample)
    error = float(np.max(np.abs(circle_numpy(exported)-expected)))
    if not np.isfinite(exported).all() or not np.isfinite(error) or error > 2e-5:
        raise AssertionError('ONNX / PyTorch applied-action mismatch: '+str(error))
    return {'onnx_checked':True, 'parity_samples':len(sample), 'maximum_applied_action_error':error,
            'deterministic_output':output_name, 'sha256':sha256(model_path)}
