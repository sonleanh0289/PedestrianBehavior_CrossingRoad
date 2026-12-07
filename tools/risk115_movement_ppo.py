"""Movement-only PPO loss and entropy for the eight-action Risk115 policy."""


def install_movement_only_ppo():
    from mlagents.trainers.torch_entities.action_model import ActionModel
    from mlagents.trainers.torch_entities.distributions import GaussianDistInstance
    from mlagents.trainers.torch_entities.utils import ModelUtils
    old_evaluate = ActionModel.evaluate
    old_loss = ModelUtils.trust_region_policy_loss

    def evaluate_actions(model, inputs, masks, actions):
        # Return all eight log-prob columns as usual, but only movement entropy.
        distributions = model._get_dists(inputs, masks)
        continuous = distributions.continuous
        if continuous is None or continuous.mean.shape[-1] != 8 or distributions.discrete is not None:
            raise ValueError('Risk115 PPO requires eight continuous actions')
        log_probs, _ = model._get_probs_and_entropy(actions, distributions)
        # ML-Agents' Gaussian entropy already averages all its dimensions.
        movement = GaussianDistInstance(continuous.mean[:, :2], continuous.std[:, :2])
        return log_probs, movement.entropy().squeeze(1)

    def movement_loss(advantages, log_probs, old_log_probs, loss_masks, epsilon):
        if log_probs.shape[-1] != 8 or old_log_probs.shape[-1] != 8:
            raise ValueError('Risk115 PPO requires eight stored log probabilities')
        return old_loss(advantages, log_probs[:, :2], old_log_probs[:, :2], loss_masks, epsilon)

    ActionModel.evaluate = evaluate_actions
    ModelUtils.trust_region_policy_loss = staticmethod(movement_loss)

    def restore():
        ActionModel.evaluate = old_evaluate
        ModelUtils.trust_region_policy_loss = staticmethod(old_loss)
    return restore
