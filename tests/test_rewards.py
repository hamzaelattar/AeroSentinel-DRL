import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

import yaml

from environment.rewards import RewardCalculator


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.calculator = RewardCalculator()

    def compute(self, **overrides):
        arguments = {
            "previous_position": (0, 0, 0),
            "current_position": (0, 0, 0),
            "waypoint": (10, 0, 0),
            "completed_patrols": 0,
            "elapsed_seconds": 0,
        }
        arguments.update(overrides)
        return self.calculator.compute(**arguments)

    def test_all_numeric_components_and_total(self):
        total, components = self.compute(
            current_position=(3, 0, 0), reached_waypoint_id=(0, 0, 1), completed_patrols=1,
            collision=True, nearest_obstacle_m=1, boundary_violation=True,
            elapsed_seconds=2, energy_consumed_wh=0.25, tracking_error=0.5, stalled=True, dangerous_speed=0.5,
        )
        expected = {
            "progress": 12, "waypoint": 25, "patrol": 100, "collision": -150,
            "proximity": -40 / 3, "boundary": -50, "time": -0.6, "energy": -5,
            "smoothness": -0.15, "stall": -25, "dangerous_speed": -20,
        }
        self.assertEqual(components.keys(), expected.keys())
        for name, value in expected.items():
            self.assertAlmostEqual(components[name], value)
        self.assertAlmostEqual(total, sum(expected.values()))

    def test_progress_is_measured_against_the_same_target(self):
        total, components = self.compute(previous_position=(8, 0, 0), current_position=(6, 0, 0))
        self.assertEqual(components["progress"], -8)
        self.assertEqual(total, -8)

        total, components = self.compute(previous_position=(9, 0, 0), current_position=(10, 0, 0),
                                         reached_waypoint_id=(0, 0, 1), waypoint=(10, 0, 0))
        self.assertEqual(components["progress"], 4)
        self.assertEqual(total, 29)
        self.assertEqual(self.compute(waypoint=None)[1]["progress"], 0)

    def test_proximity_penalties_and_charging_credit(self):
        for distance, expected in ((0, -10), (1, -20 / 3), (2, -10 / 3), (5, 0), (float("inf"), 0),
                                   (float("nan"), -10), (-1, -10)):
            with self.subTest(distance=distance):
                _, components = self.compute(nearest_obstacle_m=distance, energy_consumed_wh=-0.5, proximity_seconds=1.0)
                self.assertAlmostEqual(components["proximity"], expected)
                self.assertEqual(components["energy"], 0)
                for name in ("collision", "proximity", "boundary", "time", "energy"):
                    self.assertLessEqual(components[name], 0)

    def test_unsafe_speed_penalty_is_scaled_by_action_duration(self):
        total, components = self.compute(dangerous_speed=0.5, proximity_seconds=0.1)
        self.assertAlmostEqual(components["dangerous_speed"], -1.0)
        self.assertAlmostEqual(total, -1.0)

    def test_waypoint_and_patrol_bonuses_are_paid_only_once_per_occurrence(self):
        first = (0, 0, 1)
        second = (0, 0, 2)
        self.assertEqual(self.compute(reached_waypoint_id=first)[0], 25)
        self.assertEqual(self.compute(reached_waypoint_id=first)[0], 0)
        self.assertEqual(self.compute(reached_waypoint_id=second)[0], 25)
        self.assertEqual(self.compute(reached_waypoint_id=first)[0], 0)

        repeated_in_new_cycle = (1, 0, 1)
        total, components = self.compute(reached_waypoint_id=repeated_in_new_cycle, completed_patrols=1)
        self.assertEqual(total, 125)
        self.assertEqual(components["waypoint"], 25)
        self.assertEqual(components["patrol"], 100)
        self.assertEqual(self.compute(reached_waypoint_id=repeated_in_new_cycle, completed_patrols=1)[0], 0)
        self.assertEqual(self.compute(completed_patrols=2)[0], 100)

        self.calculator.reset()
        self.assertEqual(self.compute(reached_waypoint_id=first)[0], 25)

    def test_coefficients_are_fixed_even_if_yaml_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "rewards.yaml"
            defaults = vars(self.calculator.coefficients).copy()
            config.write_text(yaml.safe_dump(defaults), encoding="utf-8")
            self.calculator = RewardCalculator(config)

            defaults["progress"] = 7
            config.write_text(yaml.safe_dump(defaults), encoding="utf-8")
            with self.assertRaises(FrozenInstanceError):
                self.calculator.coefficients.progress = 7
            self.calculator.reset()
            self.assertEqual(self.compute(current_position=(1, 0, 0))[0], 4)

            self.calculator = RewardCalculator(config)
            self.assertEqual(self.compute(current_position=(1, 0, 0))[0], 7)

    def test_invalid_event_or_time_does_not_consume_a_waypoint_bonus(self):
        waypoint_id = (0, 0, 1)
        with self.assertRaises(ValueError):
            self.compute(reached_waypoint_id=waypoint_id, elapsed_seconds=-1)
        self.assertEqual(self.compute(reached_waypoint_id=waypoint_id)[0], 25)
        self.compute(completed_patrols=1)
        with self.assertRaises(ValueError):
            self.compute(completed_patrols=0)
