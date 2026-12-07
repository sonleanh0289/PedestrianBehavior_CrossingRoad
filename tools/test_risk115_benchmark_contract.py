from collections import Counter
import unittest

from risk115_benchmark_suite import BLOCKS, NEAR_TRAFFIC_ETAS
from test_risk115_benchmark100 import outcome_summary
from test_v7_20_seeds import NEAR_TRAFFIC_ENV, RISK115_FACING_RECOVERY_ENV, parse_args
from multivehicle_v7 import RISK_BEHAVIOR


class Risk115BenchmarkTests(unittest.TestCase):
    def test_standard_rollout_defaults_to_100_fixed_seeds(self):
        args = parse_args(['--model', 'model.onnx'])
        self.assertEqual((args.seed_start, args.limit, args.near_traffic), (91001, 100, False))

    def test_explicit_legacy_and_smoke_counts(self):
        args = parse_args(['--model', 'model.onnx', '--seed-start', '71001', '--limit', '20'])
        self.assertEqual((args.seed_start, args.limit), (71001, 20))
        self.assertEqual(parse_args(['--model', 'model.onnx', '--limit', '1']).limit, 1)

    def test_frozen_near_block_keeps_its_own_count_and_rejects_full_range(self):
        argv = ['--model', 'model.onnx', '--behavior', RISK_BEHAVIOR,
                '--env', str(NEAR_TRAFFIC_ENV), '--benchmark-block', 'near_a']
        args = parse_args(argv)
        self.assertEqual((args.seed_start, args.limit, args.near_traffic), (91061, 20, True))
        with self.assertRaises(SystemExit):
            parse_args(argv + ['--limit', '100'])

    def test_frozen_seed_partition_and_near_eta_balance(self):
        combos = [(seed, block.eta(seed)) for block in BLOCKS.values() for seed in block.seeds()]
        self.assertEqual(len(combos), 100)
        self.assertEqual({seed for seed, _ in combos}, set(range(91001, 91101)))
        self.assertEqual(Counter(eta for _, eta in combos), {None:60, **dict.fromkeys(NEAR_TRAFFIC_ETAS, 10)})
        actual = {seed+1 for seed, _ in combos}
        self.assertTrue(actual.isdisjoint(range(31002, 31022)))
        self.assertTrue(actual.isdisjoint(range(71002, 71022)))

    def test_facing_recovery_pins_its_build_for_both_traffic_types(self):
        argv = ['--model', 'model.onnx', '--behavior', RISK_BEHAVIOR,
                '--env', str(RISK115_FACING_RECOVERY_ENV), '--benchmark-variant', 'facing_recovery']
        for block, near in (('normal_a', False), ('near_a', True)):
            args = parse_args(argv + ['--benchmark-block', block])
            self.assertEqual((args.near_traffic, args.limit), (near, 20))
        with self.assertRaises(SystemExit):
            parse_args(argv)
        wrong = ['--model', 'model.onnx', '--behavior', RISK_BEHAVIOR,
                 '--env', str(NEAR_TRAFFIC_ENV), '--benchmark-variant', 'facing_recovery']
        with self.assertRaises(SystemExit):
            parse_args(wrong + ['--benchmark-block', 'near_a'])

    def test_aggregate_counts_all_episodes_and_exposes_zero_outcomes(self):
        rows = [
            dict(outcome='success', duration_seconds=12., traffic_wait=True, go_after_wait=True, max_retreat_m=0.),
            dict(outcome='collision', duration_seconds=5., traffic_wait=False, go_after_wait=False, max_retreat_m=2.01),
            dict(outcome='out_of_bounds', duration_seconds=4., traffic_wait=False, go_after_wait=False, max_retreat_m=1.),
        ]
        r = outcome_summary(rows)
        self.assertEqual(r['outcomes'], {'success':1, 'collision':1, 'out_of_bounds':1, 'timeout':0, 'fall':0})
        self.assertAlmostEqual(r['success_rate'], 1/3)
        self.assertEqual(r['wait_then_go'], 1)
        self.assertEqual(r['retreated_over_2m'], 1)
        self.assertIsNone(outcome_summary([])['success_rate'])



if __name__ == '__main__':
    unittest.main()
