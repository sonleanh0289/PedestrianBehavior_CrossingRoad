"""Use decision-aligned observed actions in the behavioral cloning module."""
from pathlib import Path

import numpy as np

from imitation_pipeline import classify, class_weights, imitation_loss, load_dataset


def install_environment_bc(sampling_plan=None, sampling_seed=12345, *, hand_loss_weight=.5):
    from mlagents.trainers.torch_entities.components.bc.module import BCModule
    from mlagents.trainers.optimizer import torch_optimizer
    from mlagents.trainers.trajectory import ObsUtil
    from mlagents.trainers.buffer import BufferKey, AgentBuffer
    from mlagents.torch_utils import torch

    class EnvironmentActionBCModule(BCModule):
        def __init__(self, policy, settings, policy_learning_rate, default_batch_size, default_num_epoch):
            super().__init__(policy, settings, policy_learning_rate, default_batch_size, default_num_epoch)
            if self.policy.use_recurrent:
                raise ValueError('This imitation module requires a feed-forward actor')
            # Use exactly the same decision-aligned, nonterminal samples as the
            # offline baseline. The stock directory loader concatenates files.
            data, arrays=load_dataset(Path(settings.demo_path).parent)
            self.environment_speed_mapping = data.get('speed_mapping')
            self.policy.imitation_speed_mapping = self.environment_speed_mapping
            self.environment_facing_indices = data.get('class_facing_indices',(4,5))
            self.policy.imitation_class_facing_indices = self.environment_facing_indices
            obs=arrays['train_obs'];actions=arrays['train_actions']
            self.demonstration_buffer=AgentBuffer()
            for x,y in zip(obs,actions):
                self.demonstration_buffer[ObsUtil.get_name_at(0)].append(x)
                self.demonstration_buffer[BufferKey.CONTINUOUS_ACTION].append(y)
            self.n_sequences=max(1,min(self.batch_size,len(obs)))
            faces=arrays.get('train_facings')
            labels=classify(obs,actions,self.environment_speed_mapping,self.environment_facing_indices,faces)
            self.environment_class_weights=class_weights(labels)
            self.uses_auxiliary_class_facing=faces is not None
            if self.uses_auxiliary_class_facing:
                # Group weights are supervision metadata, never extra observations.
                for label in labels:self.demonstration_buffer['imitation_class_label'].append(int(label))
            if sampling_plan is not None:
                probability, masks, _ = sampling_plan
                if len(probability) != len(obs) or self.policy.sequence_length != 1:
                    raise ValueError('Transition sampling requires matching feed-forward training rows')
                self.transition_probability = probability
                self.transition_masks = masks
                self.transition_arrays = obs, actions
                if self.uses_auxiliary_class_facing:self.transition_labels=labels
                self.transition_rng = np.random.default_rng(sampling_seed)

        def _update_batch(self, mini_batch_demo, n_sequences):
            obs=np.asarray(ObsUtil.from_buffer(mini_batch_demo,1)[0],dtype=np.float32)
            actions=np.asarray(mini_batch_demo[BufferKey.CONTINUOUS_ACTION],dtype=np.float32)
            labels=(np.asarray(mini_batch_demo['imitation_class_label'],dtype=np.int64) if self.uses_auxiliary_class_facing
                    else classify(obs,actions,self.environment_speed_mapping,self.environment_facing_indices))
            weights=self.environment_class_weights[labels]
            device=next(self.policy.actor.parameters()).device
            x=torch.as_tensor(obs,device=device);y=torch.as_tensor(actions,device=device)
            w=torch.as_tensor(weights,device=device)
            self.optimizer.zero_grad()
            loss,mse=imitation_loss(self.policy.actor,x,y,w,hand_loss_weight=hand_loss_weight)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite imitation anchor loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(self.policy.actor.parameters(),1.)
            self.optimizer.step()
            return {'loss':float(mse.detach().cpu())}

        def update(self):
            if sampling_plan is None:
                stats=super().update()
            else:
                from bc_transition_sampling import sampled_update
                stats=sampled_update(self)
            stats['Losses/BC Environment MSE']=stats['Losses/Pretraining Loss']
            return stats

    torch_optimizer.BCModule=EnvironmentActionBCModule
    return EnvironmentActionBCModule
