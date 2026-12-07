import unittest

import numpy as np

from learn_risk115_sidewalk_bc import demo_batch_sampler
from v7_sidewalk_bc import QUOTAS, trial_masks


def example(facing=1.):
    n = 60
    times = np.arange(n) * .02
    velocity = np.zeros((n, 2))
    velocity[:24, 0] = -.40
    velocity[30:, 0] = .40
    x = -4.46 + np.cumsum(velocity[:, 0]) * .02
    obs = np.zeros((n, 115))
    obs[:, [109, 5, 7, 10]] = [facing, 1., .20, -.2]
    actions = np.zeros((n, 8))
    actions[:, :2] = velocity / 4.5
    return times, x, velocity, obs, actions


class SidewalkBC(unittest.TestCase):
    def test_keeps_true_step_and_forward_return_not_body_turn(self):
        result = trial_masks(*example(), 4.5)
        self.assertTrue(result["retreat"].any())
        self.assertTrue(result["resume"].any())
        self.assertTrue((np.sum(list(result.values()), axis=0) == 1).all())
        self.assertFalse(trial_masks(*example(-1.), 4.5)["retreat"].any())

    def test_retreat_and_return_do_not_bridge_a_gap_in_tracking(self):
        times, x, velocity, obs, actions = example()
        times[28:] += .20
        result = trial_masks(times, x, velocity, obs, actions, 4.5)
        self.assertFalse(result["retreat"].any())

    def test_sampling_is_reproducible_and_balanced_by_demo_not_rows(self):
        ids = np.repeat([0, 1], [1, 199])
        groups = {k: np.arange(len(ids)) for k in QUOTAS}
        draw = demo_batch_sampler(groups, ids, seed=42)
        other = demo_batch_sampler(groups, ids, seed=42)
        np.testing.assert_array_equal(draw(), other())
        indices = np.concatenate([draw() for _ in range(40)])
        self.assertEqual(len(indices), 128*40)
        self.assertGreater((indices == 0).mean(), .45)
        self.assertLess((indices == 0).mean(), .55)
