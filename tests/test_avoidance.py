import unittest

import numpy as np

from environment.avoidance import DirectionalAvoidance


class DirectionalAvoidanceTests(unittest.TestCase):
    def setUp(self):
        self.guard = DirectionalAvoidance({"enabled": True, "history_size": 4}, 0.25, 3.0)
        self.directions = np.eye(3)

    def record(self, time, ahead, side=30.0):
        self.guard.record(time, self.directions, [ahead, side, 30.0], 30.0)

    def test_empty_path_and_side_obstacle_allow_motion(self):
        self.record(0.0, 30.0, side=0.8)
        command, risk, ttc = self.guard.limit([3, 0, 0], [0, 0, 0])
        np.testing.assert_allclose(command, [3, 0, 0])
        self.assertEqual(risk, 0)
        self.assertIsNone(ttc)

    def test_close_obstacle_limits_speed_in_its_direction(self):
        self.record(0.0, 1.0)
        command, risk, _ = self.guard.limit([3, 0, 0], [0, 0, 0])
        self.assertAlmostEqual(command[0], 0.5 / 0.85)
        self.assertGreater(risk, 0)
        lateral, risk, _ = self.guard.limit([0, 3, 0], [0, 0, 0])
        np.testing.assert_allclose(lateral, [0, 3, 0])
        self.assertEqual(risk, 0)

    def test_closing_range_tightens_the_speed_limit_and_reset_clears_history(self):
        self.record(0.0, 2.5)
        self.record(0.1, 2.3)
        self.record(0.2, 2.1)
        command, risk, ttc = self.guard.limit([3, 0, 0], [0, 0, 0])
        self.assertLess(command[0], (2.1 - 0.5) / 0.85)
        self.assertGreater(risk, 0)
        self.assertAlmostEqual(ttc, (2.1 - 0.5) / 2.0)
        self.guard.reset()
        command, risk, ttc = self.guard.limit([3, 0, 0], [0, 0, 0])
        np.testing.assert_allclose(command, [3, 0, 0])
        self.assertEqual(risk, 0)
        self.assertIsNone(ttc)

    def test_disabled_guard_preserves_legacy_commands(self):
        guard = DirectionalAvoidance({}, 0.25, 3)
        guard.record(0, self.directions, [0.5, 30, 30], 30)
        command, risk, ttc = guard.limit([3, 0, 0], [0, 0, 0])
        np.testing.assert_allclose(command, [3, 0, 0])
        self.assertEqual(risk, 0)
        self.assertIsNone(ttc)
