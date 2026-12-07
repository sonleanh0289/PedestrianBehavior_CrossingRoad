from pathlib import Path
import unittest

import numpy as np
import yaml

from imitation_pipeline import load_dataset
from learn_risk115_gail_then_ppo import (
    BUDGET, GAIL_RUN, OBS, SamplingDemoBuffer, discriminator_batch, movement_axes,
    validate_handoff, validate_phase,
)
from multivehicle_v7 import RISK_BEHAVIOR
from v7_gail_sampling import classify_trial, sampling_plan

PRIVATE_DATASET = Path('TrainingData/ImitationVRV7Risk115_51_20261115')


class Risk115SequentialGAILTests(unittest.TestCase):
    def test_applied_movement_is_matched_and_hands_are_ignored(self):
        expert = np.array([[.25, -.5, 1., .5, .2, .1, .5, .1],
                           [1., 1., 0., 0., 0., 0., 0., 0.]], dtype=np.float32)
        latent = expert * np.float32(3.)
        latent[:, 2:] = -10.
        latent[1, :2] = 9.
        result = movement_axes(latent, rollout=True)
        np.testing.assert_allclose(result, movement_axes(expert, rollout=False))
        np.testing.assert_allclose(result[1], [2**-.5, 2**-.5])
        from mlagents.trainers.buffer import BufferKey
        batch = discriminator_batch(np.zeros((2, 115), np.float32), latent, rollout=True)
        self.assertEqual(np.asarray(batch[BufferKey.CONTINUOUS_ACTION]).shape, (2, 2))
        np.testing.assert_array_equal(batch[BufferKey.DONE], [0., 0.])

    def test_config_has_one_reward_per_phase_and_same_ppo_settings(self):
        from mlagents.plugins.trainer_type import register_trainer_plugins
        from mlagents.trainers.settings import RunOptions
        register_trainer_plugins()
        path = Path('config')
        gail = yaml.safe_load((path/'pedestrian_vr_v7_risk115_rear2_gail_scratch_1m.yaml').read_text())
        ppo = yaml.safe_load((path/'pedestrian_vr_v7_risk115_rear2_ppo_from_gail_1m.yaml').read_text())
        self.assertEqual(gail['engine_settings'], ppo['engine_settings'])
        self.assertEqual({k:v for k,v in gail['behaviors'][RISK_BEHAVIOR].items() if k != 'reward_signals'},
                         {k:v for k,v in ppo['behaviors'][RISK_BEHAVIOR].items() if k != 'reward_signals'})
        for phase, cfg in (('gail', gail), ('ppo', ppo)):
            validate_phase(phase, RunOptions.from_dict(cfg).behaviors[RISK_BEHAVIOR])

    def test_handoff_requires_completed_gail_and_verified_environment(self):
        data, build = {'fingerprint':'dataset'}, {'level0':'build'}
        record = dict(stage='gail', run_id=GAIL_RUN, initializer_run=None, training_reward='gail',
                      dataset_fingerprint='dataset', unity_build_sha256=build, configured_steps=BUDGET,
                      environment_steps=BUDGET+7)
        final = {'steps':BUDGET+7}
        validate_handoff(record, final, GAIL_RUN, data, build, BUDGET)
        for key, value in [('environment_steps', BUDGET-1), ('unity_build_sha256', {}), ('training_reward','extrinsic')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_handoff({**record,key:value}, final, GAIL_RUN, data, build, BUDGET)

    def test_wait_then_go_requires_traffic_and_does_not_bridge_missing_time(self):
        time = np.arange(40, dtype=float) * .02
        actions = np.zeros((40, 8), np.float32)
        actions[20:, 0] = .1
        obs = np.zeros((40, 115), np.float32)
        obs[:20, 111:113] = [.6, 1.]
        x = np.full(40, -4.4)
        masks = classify_trial(time, x, actions, obs, 4.5)
        self.assertTrue(masks['wait'][:20].all() and masks['start'][20:].all())
        time[20:] += .3
        self.assertFalse(classify_trial(time, x, actions, obs, 4.5)['start'].any())
        obs[:, 111:113] = 0.
        self.assertFalse(classify_trial(time, x, actions, obs, 4.5)['wait'].any())

    @unittest.skipUnless((PRIVATE_DATASET/'manifest.json').is_file(), 'Requires the private Risk115 dataset')
    def test_paired_bc_uses_neither_unpaired_wait_nor_hand_loss_targets(self):
        from v7_wait_transition_bc import ROWS_PER_GROUP, WaitTransitionBC, plan_wait_bc
        from imitation_pipeline import make_policy

        t = np.arange(130, dtype=float) * .02
        x = np.full(130, -4.4)
        obs = np.zeros((130, 115), np.float32)
        obs[:, 111:113] = [.6, 1.]
        actions = np.zeros((130, 8), np.float32)
        masks = classify_trial(t, x, actions, obs, 4.5, paired_wait=True)
        self.assertFalse(masks['wait'].any())
        actions[100:120, 0] = .1
        masks = classify_trial(t, x, actions, obs, 4.5, paired_wait=True)
        self.assertTrue(masks['wait'][99] and masks['start'][100])
        self.assertFalse(masks['wait'][0] or masks['wait'][125])
        dataset = Path('TrainingData/ImitationVRV7Risk115_51_20261115')
        manifest, arrays = load_dataset(dataset)
        idx, receipt = plan_wait_bc(dataset, manifest, arrays)
        self.assertTrue(receipt['movement_only'])
        self.assertEqual(set(idx), {'wait','start'})
        policy = make_policy(dataset, 21, 'cpu', 'multivehicle115_risk_v7')
        original = arrays['train_actions'].copy()
        bc = WaitTransitionBC(policy, arrays, idx, 7.5e-5, 21)
        ob, target = bc.minibatch()
        self.assertEqual(ob.shape, (2*ROWS_PER_GROUP, 115))
        np.testing.assert_array_equal(target[:ROWS_PER_GROUP, :2], 0.)
        self.assertTrue((target[ROWS_PER_GROUP:, 0] > 0).all())
        self.assertTrue(np.isfinite(bc.update()['Wait BC/Movement MSE']))
        np.testing.assert_array_equal(original, arrays['train_actions'])

    def test_short_yield_rejects_departing_car_and_excess_retreat(self):
        from v7_short_yield import short_yield_masks
        t = np.arange(85, dtype=float) * .02
        a = np.zeros((len(t), 8), np.float32)
        v = np.zeros(len(t))
        v[10:35], v[38:72] = -.6, .7
        a[:, 0] = v / 4.5
        x = -4.4 + np.cumsum(v)*.02
        obs = np.zeros((len(t), 115), dtype=np.float32)
        obs[:, [5, 7, 10, 17]] = [1., .12, -.333, .6]
        masks = short_yield_masks(t, x, a, obs, 4.5)
        self.assertTrue(masks['truck_reverse'][11] and masks['truck_return'][40])
        self.assertFalse(masks['reverse'][8] or masks['return'][37] or masks['return'][70])
        x[20:35] -= 2.
        self.assertFalse(short_yield_masks(t, x, a, obs, 4.5)['return'].any())
        x[20:35] += 2.
        obs[:, 10] *= -1.
        self.assertFalse(short_yield_masks(t, x, a, obs, 4.5)['reverse'].any())

    @unittest.skipUnless((PRIVATE_DATASET/'manifest.json').is_file(), 'Requires the private Risk115 dataset')
    def test_verified_train_split_changes_only_expert_sampling(self):
        root = Path('TrainingData/ImitationVRV7Risk115_51_20261115')
        manifest, arrays = load_dataset(root)
        uniform, u = sampling_plan(root, manifest, arrays, targeted=False)
        targeted, t = sampling_plan(root, manifest, arrays, targeted=True)
        self.assertEqual(t['train_demos'], 41)
        self.assertEqual(targeted.shape, uniform.shape)
        self.assertAlmostEqual(targeted.sum(), 1.)
        self.assertTrue(np.all(targeted > 0.))
        for name in ('wait', 'start', 'recovery'):
            self.assertGreater(t['groups'][name]['expected_fraction'], u['groups'][name]['expected_fraction'])
        demo_obs = np.arange(4 * 115, dtype=np.float32).reshape(4, 115)
        batch = discriminator_batch(demo_obs, np.zeros((4, 8), np.float32), rollout=False)
        sampler = SamplingDemoBuffer(batch, [0., 0., 1., 0.], seed=3)
        np.testing.assert_array_equal(sampler.sample_mini_batch(8)[OBS], np.repeat(demo_obs[2:3], 8, axis=0))


if __name__ == '__main__':
    unittest.main()
