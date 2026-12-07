"""BC-only policy updates with the Unity environment-step clock."""
import math

from imitation_feedback import install_actor_filter
from imitation_pipeline import load_warm_start
from learn_imitation_anchor import install_environment_bc


def install_bc_only(mode, on_created=None, *, sampling_plan=None, sampling_seed=12345,
                    hand_loss_weight=.5, initializer=None):
    from mlagents.torch_utils import torch
    from mlagents.trainers.ppo.trainer import PPOTrainer
    from mlagents.trainers.ppo.optimizer_torch import TorchPPOOptimizer
    from mlagents.trainers.optimizer import torch_optimizer
    originals = (PPOTrainer.create_policy, PPOTrainer.create_optimizer,
                 PPOTrainer._update_policy, TorchPPOOptimizer.update,
                 TorchPPOOptimizer.get_modules, torch_optimizer.BCModule)
    install_environment_bc(sampling_plan, sampling_seed,hand_loss_weight=hand_loss_weight)
    counters = {'bc_update_events': 0, 'ppo_updates': 0}

    def create_policy(trainer, *args, **kwargs):
        policy = originals[0](trainer, *args, **kwargs)
        install_actor_filter(policy.actor, mode)
        distribution = policy.actor.action_model._continuous_distribution
        if initializer is not None:
            load_warm_start(policy, initializer)
        else:
            with torch.no_grad(): distribution.log_sigma.fill_(math.log(3 * .03))
        distribution.log_sigma.requires_grad_(False)
        if on_created is not None: on_created(policy)
        return policy

    def create_optimizer(trainer):
        optimizer = originals[1](trainer)
        if optimizer.bc_module is None: raise ValueError('Missing demo BC module')
        for parameter in optimizer.critic.parameters(): parameter.requires_grad_(False)
        return optimizer

    def bc_update(trainer):
        if trainer.optimizer.bc_module is None: raise ValueError('Missing BC module')
        # No trajectory minibatch, advantages, critic loss, entropy or reward
        # gradients enter this update. Only recorded demonstration samples do.
        stats = trainer.optimizer.bc_module.update()
        counters['bc_update_events'] += 1
        for key, value in stats.items(): trainer._stats_reporter.add_stat(key, value)
        trainer._stats_reporter.add_stat('BC Only/Environment Steps', trainer.get_step)
        trainer._stats_reporter.add_stat('BC Only/Update Events', counters['bc_update_events'])
        trainer.cumulative_returns_since_policy_update.clear()
        trainer._clear_update_buffer()
        return True

    def forbidden_rl_update(*args, **kwargs):
        raise RuntimeError('BC_ONLY_GUARD: PPO gradient updates are forbidden')

    PPOTrainer.create_policy = create_policy
    PPOTrainer.create_optimizer = create_optimizer
    PPOTrainer._update_policy = bc_update
    TorchPPOOptimizer.update = forbidden_rl_update
    TorchPPOOptimizer.get_modules = lambda self: {}  # Save actor + clock, never a PPO critic/optimizer.

    def restore():
        (PPOTrainer.create_policy, PPOTrainer.create_optimizer, PPOTrainer._update_policy,
         TorchPPOOptimizer.update, TorchPPOOptimizer.get_modules, torch_optimizer.BCModule) = originals
    return counters, restore
