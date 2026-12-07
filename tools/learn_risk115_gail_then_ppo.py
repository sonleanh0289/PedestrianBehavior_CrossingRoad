"""Two independent Risk115 Rear2 phases: GAIL-only, then environment-only PPO."""
import json
from pathlib import Path
import sys

import numpy as np
from mlagents.torch_utils import default_device, torch
from mlagents.trainers.buffer import AgentBuffer, BufferKey
from mlagents.trainers.settings import RewardSignalType
from mlagents.trainers.torch_entities.components.reward_providers.base_reward_provider import BaseRewardProvider
from mlagents.trainers.torch_entities.components.reward_providers.gail_reward_provider import (
    DiscriminatorNetwork, GAILRewardProvider,
)
from mlagents.trainers.trajectory import ObsUtil
from mlagents_envs.base_env import ActionSpec, BehaviorSpec

from imitation_feedback import install_actor_filter
from imitation_pipeline import evaluate, load_dataset, load_warm_start, make_policy, sha256, verify_export
from risk115_movement_ppo import install_movement_only_ppo
from multivehicle_v7 import RISK_BEHAVIOR, RISK_MODE, RISK_SCHEMA, RISK_SIZE

GAIL_RUN = 'vr_v7_51_risk115_rear2_gail1m_scratch_01'
PPO_RUN = 'vr_v7_51_risk115_rear2_gail1m_ppo1m_01'
SAMPLING_RUNS = {
    'control': 'vr_v7_51_risk115_rear2_gail_control100k_01',
    'targeted': 'vr_v7_51_risk115_rear2_gail_targeted100k_01',
}
WAIT_BC_RUN = 'vr_v7_51_risk115_rear2_gail_targeted_bc_wait100k_01'
RECOVERY_BC_RUN = 'vr_v7_51_risk115_rear2_gail_recovery_bc50k_01'
WAIT_BC_BASELINE = Path('Baselines/Risk115_GAIL_WaitBC100k')
REAR2_BUILD = 'CrossingVRV7Risk115Rear2'
RISK_GAIL_TRAIN = Path('TrainingData/ImitationVRV7Risk115_51_20261115/train')
REAR2 = Path('Builds') / REAR2_BUILD / (REAR2_BUILD + '.exe')
BUDGET = 1_000_000
SAMPLING_BUDGET = 100_000
RECOVERY_BC_BUDGET = 50_000
SMOKE_BUDGET = 320
OBS = ObsUtil.get_name_at(0)


def movement_axes(actions, *, rollout):
    values = np.asarray(actions, np.float32)
    if values.ndim != 2 or values.shape[1] != 8 or not np.isfinite(values).all():
        raise ValueError('Expected eight finite Risk115 continuous actions')
    xy = values[:, :2]
    if rollout:
        # ML-Agents stores Gaussian samples, not the clipped action sent to Unity.
        xy = np.clip(xy, -3., 3.) / 3.
    xy = np.clip(xy, -1., 1.)
    return xy / np.maximum(1., np.linalg.norm(xy, axis=1, keepdims=True))


def discriminator_batch(obs, actions, *, rollout):
    batch = AgentBuffer()
    batch[OBS].extend(obs)
    batch[BufferKey.CONTINUOUS_ACTION].extend(movement_axes(actions, rollout=rollout))
    # Stock action-conditioned GAIL also reads done. Mask it on both sides so
    # it cannot distinguish concatenated demo endpoints from rollout endings.
    batch[BufferKey.DONE].extend(np.zeros(len(obs), dtype=np.float32))
    return batch


class SamplingDemoBuffer(AgentBuffer):
    def __init__(self, original, probability, seed):
        super().__init__()
        for key, field in original.items():
            self[key] = field
        self.probability = np.asarray(probability, dtype=np.float64)
        if (self.probability.shape != (self.num_experiences,) or not np.isfinite(self.probability).all()
                or np.any(self.probability < 0) or not np.isclose(self.probability.sum(), 1.)):
            raise ValueError('Expert sampling probabilities must match the verified demo buffer')
        self.rng = np.random.default_rng(seed)

    def sample_mini_batch(self, batch_size, sequence_length=1):
        if sequence_length != 1:
            raise ValueError('Targeted GAIL sampling is decision-level only')
        indices = self.rng.choice(self.num_experiences, batch_size, replace=True, p=self.probability)
        batch = AgentBuffer()
        for key, field in self.items():
            batch[key].extend([field[i] for i in indices])
        return batch


def movement_discriminator(specs, settings):
    movement = BehaviorSpec(specs.observation_specs, ActionSpec.create_continuous(2))
    return DiscriminatorNetwork(movement, settings)


class Rear2GAILRewardProvider(GAILRewardProvider):
    def __init__(self, specs, settings, arrays, *, discriminator_state=None, probability=None, seed=24680):
        if (tuple(o.shape for o in specs.observation_specs) != ((RISK_SIZE,),)
                or specs.action_spec != ActionSpec.create_continuous(8) or not settings.use_actions):
            raise ValueError('Rear2 GAIL needs Risk115, eight continuous actions, and movement conditioning')
        BaseRewardProvider.__init__(self, specs, settings)
        self._discriminator_network = movement_discriminator(specs, settings).to(default_device())
        if discriminator_state is not None:
            self._discriminator_network.load_state_dict(discriminator_state, strict=True)
        self._demo_buffer = discriminator_batch(arrays['train_obs'], arrays['train_actions'], rollout=False)
        if probability is not None:
            self._demo_buffer = SamplingDemoBuffer(self._demo_buffer, probability, seed)
        self.optimizer = torch.optim.Adam(self._discriminator_network.parameters(), lr=settings.learning_rate)

    @property
    def name(self):
        return 'GAIL'

    def evaluate(self, mini_batch):
        return super().evaluate(discriminator_batch(mini_batch[OBS], mini_batch[BufferKey.CONTINUOUS_ACTION], rollout=True))

    def update(self, mini_batch):
        return super().update(discriminator_batch(mini_batch[OBS], mini_batch[BufferKey.CONTINUOUS_ACTION], rollout=True))


def validate_phase(stage, settings):
    n = settings.network_settings
    if (settings.trainer_type != 'ppo' or settings.hyperparameters.shared_critic or settings.behavioral_cloning is not None
            or (n.hidden_units, n.num_layers, n.normalize, n.memory) != (128, 2, False, None)
            or settings.max_steps != BUDGET or settings.init_path is not None):
        raise ValueError('Both phases require the same Risk115 actor, fresh optimizer and a one-million-step budget')
    signals = {key.value: value for key, value in settings.reward_signals.items()}
    if stage == 'gail':
        signal = signals.get('gail')
        if (set(signals) != {'gail'} or Path(signal.demo_path).resolve() != RISK_GAIL_TRAIN.resolve()
                or not signal.use_actions or signal.use_vail or (signal.strength, signal.gamma) != (1., .99)):
            raise ValueError('Phase 1 must learn only from GAIL on the prepared Risk115 train split')
    else:
        signal = signals.get('extrinsic')
        if set(signals) != {'extrinsic'} or (signal.strength, signal.gamma) != (1., .999):
            raise ValueError('Phase 2 must only use the unchanged Rear 2m environment reward')


def validate_handoff(record, final, expected, dataset, build, required_steps, *, sampling_source=None):
    if (record.get('stage') != 'gail' or record.get('run_id') != expected
            or record.get('sampling_arm') != sampling_source
            or record.get('initializer_run') != (GAIL_RUN if sampling_source == 'targeted' else None)
            or record.get('training_reward') != 'gail'
            or record.get('dataset_fingerprint') != dataset['fingerprint'] or record.get('unity_build_sha256') != build
            or record.get('configured_steps') != required_steps or record.get('environment_steps', 0) < required_steps
            or final.get('steps') != record['environment_steps']):
        raise ValueError('Phase 2 requires the completed, compatible GAIL phase from this experiment')


def validate_wait_bc_baseline(record, dataset, build):
    if (record.get('run_id') != WAIT_BC_RUN or record.get('stage') != 'gail'
            or record.get('sampling_arm') != 'targeted' or record.get('smoke') is not False
            or record.get('initializer_run') != SAMPLING_RUNS['targeted'] or record.get('training_reward') != 'gail'
            or record.get('configured_steps') != SAMPLING_BUDGET or record.get('environment_steps', 0) < SAMPLING_BUDGET
            or record.get('dataset_fingerprint') != dataset['fingerprint'] or record.get('unity_build_sha256') != build
            or record.get('wait_bc_updates', 0) < 1):
        raise ValueError('Recovery BC requires the frozen, completed Targeted + wait BC baseline')


def main():
    from mlagents.trainers import learn
    from mlagents.trainers.model_saver.torch_model_saver import TorchModelSaver
    from mlagents.trainers.ppo.trainer import PPOTrainer
    from mlagents.trainers.torch_entities.components.reward_providers.reward_provider_factory import NAME_TO_CLASS

    phases = [arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--stage=')]
    if len(phases) != 1 or phases[0] not in ('gail', 'ppo'):
        raise ValueError('Select exactly one phase: --stage=gail or --stage=ppo')
    stage = phases[0]
    arms = [arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--sampling-arm=')]
    if len(arms) > 1 or (arms and (arms[0] not in SAMPLING_RUNS or stage != 'gail')):
        raise ValueError('Expert sampling comparison requires --stage=gail and one valid arm')
    arm = arms[0] if arms else None
    wait_bc = '--wait-transition-bc' in sys.argv
    recovery_bc = '--recovery-bc' in sys.argv
    use_aux_bc = wait_bc or recovery_bc
    if use_aux_bc and (stage != 'gail' or arm is not None or (wait_bc and recovery_bc)):
        raise ValueError('Each auxiliary BC mode is a separate GAIL continuation')
    check, smoke = '--check-only' in sys.argv, '--smoke-test' in sys.argv
    sys.argv = [a for a in sys.argv if a not in ('--check-only', '--smoke-test', '--wait-transition-bc', '--recovery-bc')
                and not a.startswith(('--stage=', '--sampling-arm='))]
    options = learn.parse_command_line()
    checkpoint, env = options.checkpoint_settings, options.env_settings
    root = Path(checkpoint.write_path)
    expected = (RECOVERY_BC_RUN if recovery_bc else WAIT_BC_RUN if wait_bc else SAMPLING_RUNS[arm] if arm
                else GAIL_RUN if stage == 'gail' else PPO_RUN) + ('_smoke' if smoke else '')
    results = Path(checkpoint.results_dir)
    required_root = Path('TestResults/Rear2GAILThenPPO' if smoke else 'results').resolve()
    results_valid = results.resolve().is_relative_to(required_root) if smoke else results.resolve() == required_root
    if (checkpoint.resume or checkpoint.force or checkpoint.inference or checkpoint.initialize_from is not None
            or checkpoint.run_id != expected or root.exists() or set(options.behaviors) != {RISK_BEHAVIOR}
            or not results_valid
            or not env.env_path or Path(env.env_path).resolve() != REAR2.resolve() or not REAR2.is_file()
            or env.num_envs != 1 or env.num_areas != 1 or env.env_args or options.environment_parameters):
        raise ValueError('Use the dedicated launcher, a fresh run and the unchanged Rear 2m standalone build')
    settings = options.behaviors[RISK_BEHAVIOR]
    validate_phase(stage, settings)
    if arm or use_aux_bc:
        settings.max_steps = RECOVERY_BC_BUDGET if recovery_bc else SAMPLING_BUDGET
        settings.checkpoint_interval = 25_000
        settings.keep_checkpoints = 5
    if smoke:
        settings.max_steps = SMOKE_BUDGET
        settings.checkpoint_interval = SMOKE_BUDGET
        settings.summary_freq = 160
        settings.hyperparameters.buffer_size = 128
        settings.hyperparameters.batch_size = 32
        settings.hyperparameters.num_epoch = 1
        settings.time_horizon = 64
    dataset_path = RISK_GAIL_TRAIN.parent
    data, arrays = load_dataset(dataset_path)
    if (data['observations'], data['actions'], data['observation_schema']) != (RISK_SIZE, 8, RISK_SCHEMA) or tuple(
        len(data['splits'][s]) for s in ('train', 'validation', 'test')
    ) != (41, 5, 5):
        raise ValueError('Expected the current 51-demo Risk115 dataset and its train/validation/test split')
    engine_files = REAR2.parent / (REAR2.stem + '_Data')
    build = {p.name: sha256(p) for p in (
        REAR2, engine_files/'level0', engine_files/'resources.assets',
        engine_files/'Managed/HumanCrossing.Runtime.dll',
    )}
    initializer, init_run, init_hash = None, None, None
    discriminator_state, probability, sampler = None, None, None
    bc_rows, bc_receipt, bc_module = None, None, None
    if stage == 'ppo' or arm or use_aux_bc:
        # Sampling smoke tests exercise the real completed 1M checkpoint, but
        # can only write inside TestResults. The original phase-2 smoke is unchanged.
        if recovery_bc:
            init_run = WAIT_BC_RUN
            source = WAIT_BC_BASELINE
            record = json.loads((source/'phase_pipeline.json').read_text(encoding='utf-8'))
            validate_wait_bc_baseline(record, data, build)
            initializer, onnx = source/'checkpoint.pt', source/(RISK_BEHAVIOR+'.onnx')
        else:
            init_run = (SAMPLING_RUNS['targeted'] if wait_bc else GAIL_RUN + ('_smoke' if smoke and not arm else ''))
            source = (Path('results') if arm or wait_bc else results)/init_run
            if not (source/'phase_pipeline.json').is_file() or not (source/'run_logs/training_status.json').is_file():
                raise FileNotFoundError('Complete the GAIL phase first (its final checkpoint and training status are required).')
            record = json.loads((source/'phase_pipeline.json').read_text(encoding='utf-8'))
            final = json.loads((source/'run_logs/training_status.json').read_text(encoding='utf-8'))[RISK_BEHAVIOR]['final_checkpoint']
            validate_handoff(record, final, init_run, data, build,
                             SAMPLING_BUDGET if wait_bc else BUDGET if arm else settings.max_steps,
                             sampling_source='targeted' if wait_bc else None)
            initializer = source/RISK_BEHAVIOR/'checkpoint.pt'
            onnx = Path(final['file_path'])
        init_hash = sha256(initializer)
        if (init_hash != record['checkpoint_sha256'] or onnx.resolve().parent != source.resolve()
                or sha256(onnx) != record['export']['sha256']):
            raise ValueError('GAIL source checkpoint or ONNX differs from its recorded final hash')
        probe = make_policy(dataset_path, env.seed, 'cpu', RISK_MODE)
        load_warm_start(probe, initializer)
        verify_export(probe, onnx, arrays['validation_obs'][:32])
        if arm or use_aux_bc:
            from v7_gail_sampling import sampling_plan
            gail_settings = settings.reward_signals[RewardSignalType.GAIL]
            discriminator_state = torch.load(initializer, map_location='cpu', weights_only=True)['Module:GAIL']
            movement_discriminator(probe.behavior_spec, gail_settings).load_state_dict(discriminator_state, strict=True)
            probability, sampler = sampling_plan(dataset_path, data, arrays, targeted=use_aux_bc or arm == 'targeted')
            sampler['rng_seed'] = env.seed
        if use_aux_bc:
            from v7_wait_transition_bc import WaitTransitionBC, plan_recovery_bc, plan_wait_bc, validation_stop
            if record['expert_sampling']['probability_sha256'] != sampler['probability_sha256']:
                raise ValueError('Wait BC continuation must preserve Targeted GAIL sampling')
            bc_rows, bc_receipt = (plan_recovery_bc if recovery_bc else plan_wait_bc)(dataset_path, data, arrays)
            bc_receipt['rng_seed'] = env.seed + 104729
            bc_receipt['learning_rate'] = settings.hyperparameters.learning_rate * bc_receipt['strength_relative_to_initial_ppo_lr']
            bc_receipt['initializer_validation_stop'] = validation_stop(probe, arrays, data['speed_mapping']['forward_mps'])
    metadata = {
        'stage': stage, 'run_id': expected, 'initializer_run': init_run, 'initializer_sha256': init_hash,
        'training_reward': 'gail' if stage == 'gail' else 'extrinsic',
        'configured_steps': settings.max_steps, 'dataset_fingerprint': data['fingerprint'], 'unity_build_sha256': build,
        'training_demos': len(data['splits']['train']) if stage == 'gail' else 0, 'smoke': smoke,
    }
    if arm or use_aux_bc:
        metadata.update(sampling_arm='targeted' if use_aux_bc else arm, expert_sampling=sampler,
                        warm_start_modules=['Policy', 'Module:GAIL'], fresh_critic_and_optimizers=True)
    if use_aux_bc:
        metadata['recovery_bc' if recovery_bc else 'wait_transition_bc'] = bc_receipt
    print(json.dumps(metadata, indent=2), flush=True)
    if check:
        print('PREFLIGHT_OK: no Unity launch or training performed.')
        return

    env.env_args = [f'--seed={env.seed}', f'--dataRoot={root.resolve() / "raw"}']
    original_create = PPOTrainer.create_policy
    original_optimizer = PPOTrainer.create_optimizer
    original_save = TorchModelSaver.save_checkpoint
    original_gail = NAME_TO_CLASS[RewardSignalType.GAIL]

    def create_policy(trainer, *args, **kwargs):
        policy = original_create(trainer, *args, **kwargs)
        install_actor_filter(policy.actor, RISK_MODE)
        if initializer is not None:
            load_warm_start(policy, initializer)
        return policy

    def create_optimizer(trainer):
        nonlocal bc_module
        optimizer = original_optimizer(trainer)
        if use_aux_bc:
            bc_module = WaitTransitionBC(trainer.policy, arrays, bc_rows, settings.hyperparameters.learning_rate,
                                         bc_receipt['rng_seed'], recovery=recovery_bc)
            optimizer.bc_module = bc_module
        return optimizer

    def save_with_receipt(saver, behavior, step):
        exported, auxiliary = original_save(saver, behavior, step)
        if behavior == RISK_BEHAVIOR:
            row = {
                **metadata, 'environment_steps': step, 'export': verify_export(saver.policy, exported, arrays['validation_obs'][:32]),
                'checkpoint_sha256': sha256(root/behavior/'checkpoint.pt'), 'validation': evaluate(saver.policy, arrays, 'validation'),
            }
            if use_aux_bc:
                row['recovery_bc_updates' if recovery_bc else 'wait_bc_updates'] = bc_module.updates if bc_module is not None else 0
                row['validation_stop_actions'] = validation_stop(saver.policy, arrays, data['speed_mapping']['forward_mps'])
            (root/'phase_pipeline.json').write_text(json.dumps(row, indent=2), encoding='utf-8')
        return exported, auxiliary

    restore_ppo = install_movement_only_ppo()
    PPOTrainer.create_policy = create_policy
    if use_aux_bc:
        PPOTrainer.create_optimizer = create_optimizer
    TorchModelSaver.save_checkpoint = save_with_receipt
    if stage == 'gail':
        NAME_TO_CLASS[RewardSignalType.GAIL] = lambda spec, conf: Rear2GAILRewardProvider(
            spec, conf, arrays, discriminator_state=discriminator_state, probability=probability, seed=env.seed,
        )
    try:
        # ML-Agents 1.1 does not reset PyTorch's default device for CPU.
        # The stage-2 ONNX comparison also uses a CPU probe before training.
        torch.set_default_device(options.torch_settings.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        learn.run_cli(options)
    finally:
        restore_ppo()
        PPOTrainer.create_policy = original_create
        PPOTrainer.create_optimizer = original_optimizer
        TorchModelSaver.save_checkpoint = original_save
        NAME_TO_CLASS[RewardSignalType.GAIL] = original_gail


if __name__ == '__main__':
    main()
