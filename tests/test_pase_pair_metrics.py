import unittest

import numpy as np

from experiments.pase_pair_cc.metrics import diagnostic


class PairMetricsTests(unittest.TestCase):
    def test_region_weighting_and_joint_mask(self):
        history = np.ones((1, 12, 10))
        target = np.ones_like(history)
        prediction = target + [3, -1, 3, -1, 999, -3, -3, -3, -3, -3]
        history[0, -1, 4] = .001  # This site is excluded for every lead.
        assignment = np.repeat([0, 1], 5)
        result = diagnostic(history, target, prediction, assignment)
        self.assertEqual(result, dict(station_mae=23/9, region_mae=2., local_mae=8/9,
                                      station_mse=65/9, region_mse=49/9, local_mse=16/9,
                                      window_regions=2, station_windows=9, regions=2))
        self.assertTrue(all(type(v) in (int, float) for v in result.values()))
        target[0, 1, 0] = np.nan  # Only three sites remain in the first region.
        result = diagnostic(history, target, prediction, assignment)
        self.assertEqual(result['regions'], 1)
        self.assertEqual(result['station_windows'], 5)
        self.assertEqual(result['local_mse'], 0.)

    def test_minimum_count_and_coverage(self):
        x = np.ones((2, 12, 9))
        y = x.copy()
        y[:, 0, :2] = 0.
        assignment = np.repeat([0, 1], [6, 3])
        with self.assertRaisesRegex(ValueError, 'No eligible'):
            diagnostic(x, y, x, assignment)
        y[1, 0, 0] = 1.
        self.assertEqual(diagnostic(x, y, x, assignment)['window_regions'], 1)

    def test_reject_prediction_dependent_exclusions_and_misalignment(self):
        x = np.ones((1, 12, 4))
        prediction = x.copy()
        prediction[0, 0, 3] = np.nan
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            diagnostic(x, x, prediction, np.zeros(4))
        with self.assertRaisesRegex(ValueError, 'aligned'):
            diagnostic(x, x, x, np.zeros(3))
