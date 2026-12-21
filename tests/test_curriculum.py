import unittest
from pathlib import Path

import numpy as np
import pybullet as p

from environment.curriculum import CurriculumDroneEnv, load_curriculum, training_distribution


ROOT = Path(__file__).resolve().parents[1]


class CurriculumTests(unittest.TestCase):
    def setUp(self):
        self.stages, self.obstacle_settings, self.regular_width = load_curriculum(ROOT / "configs" / "curriculum.yaml")

    def make_env(self, stage):
        env = CurriculumDroneEnv(stage, self.obstacle_settings, self.regular_width)
        self.addCleanup(env.close)
        return env

    def test_all_stages_have_the_same_spaces_and_expected_scene_features(self):
        expected_edges = {"edge": 1, "block": 4, "city": 40}
        for index, stage in enumerate(self.stages):
            with self.subTest(stage=stage.name):
                env = self.make_env(stage)
                observation, info = env.reset(seed=42)
                self.assertTrue(env.observation_space.contains(observation))
                self.assertEqual(env.observation_space.shape, (110,))
                self.assertEqual(env.action_space.shape, (4,))
                self.assertEqual(env.mission.graph.number_of_edges(), expected_edges[stage.route])
                self.assertEqual(bool(env.city["buildings"]), stage.buildings)
                self.assertEqual(len(env.obstacles.static_ids), stage.static_obstacles)
                self.assertEqual(len(env.obstacles.moving), stage.dynamic_obstacles)
                self.assertEqual(info["curriculum_stage"], stage.name)
                self.assertEqual(env.mission.battery.capacity_wh, stage.battery_capacity_wh or 25)
                observation, _, terminated, truncated, _ = env.step(np.zeros(4))
                self.assertFalse(terminated or truncated)
                self.assertTrue(env.observation_space.contains(observation))
                env.close()

    def test_mixed_training_samples_only_unlocked_stages_and_resets_parameters(self):
        mix = {"current_probability": .60,
               "previous_weights": {s.name: w for s, w in zip(self.stages, (1, 3, 2, 2))}}
        np.testing.assert_allclose(training_distribution(self.stages[:5], mix), [0.05, 0.15, 0.1, 0.1, 0.6])
        unlocked = [self.stages[0], self.stages[5]]
        env = CurriculumDroneEnv(unlocked[-1], self.obstacle_settings, self.regular_width,
                                 training_stages=unlocked, mix=mix)
        self.addCleanup(env.close)

        def sample():
            names = []
            for seed in (42, None, None, None, None, None, None, None):
                _, info = env.reset(seed=seed)
                names.append(info["curriculum_stage"])
                stage = env.stage
                self.assertEqual(env.max_episode_steps, stage.max_episode_steps)
                self.assertEqual(env.obstacle_settings["period_s"],
                                 stage.obstacle_period_s or self.obstacle_settings["period_s"])
                self.assertEqual(len(env.obstacles.moving), stage.dynamic_obstacles)
            return names

        first = sample()
        self.assertEqual(set(first), {s.name for s in unlocked})
        self.assertEqual(first, sample())

    def test_reference_navigation_completes_short_patrol(self):
        env = self.make_env(self.stages[0])
        for seed in (42, 43, 44, 45):
            env.reset(seed=seed)
            self.assertAlmostEqual(np.linalg.norm(np.asarray(env.mission.target) - env.mission.position), 8)
            for _ in range(env.max_episode_steps):
                _, _, terminated, truncated, info = env.step(np.zeros(4))
                if terminated or truncated:
                    break
            self.assertTrue(info["is_success"])
            self.assertEqual(info["waypoints_reached"], 2)
            self.assertEqual(info["coverage"], 1.0)

    def test_varied_city_uses_episode_seed_and_regular_city_is_fixed(self):
        regular = self.make_env(self.stages[2])
        regular.reset(seed=42)
        first = regular.city["height_map"].copy()
        regular.reset(seed=43)
        np.testing.assert_array_equal(regular.city["height_map"], first)

        varied = self.make_env(self.stages[3])
        varied.reset(seed=42)
        first = varied.city["height_map"].copy()
        varied.reset(seed=43)
        self.assertFalse(np.array_equal(varied.city["height_map"], first))

    def test_slow_dynamic_stage_has_its_own_motion_period(self):
        stage = next(stage for stage in self.stages if stage.name == "one_slow_dynamic_obstacle")
        env = self.make_env(stage)
        env.reset(seed=42)
        self.assertEqual(len(env.obstacles.moving), 1)
        self.assertEqual(env.obstacles.moving[0].period_s, 12.0)

    def test_dynamic_obstacles_move_and_seeded_lidar_noise_is_reproducible(self):
        stage = next(stage for stage in self.stages if stage.name == "dynamic_obstacles_and_noise")
        env = self.make_env(stage)
        first, _ = env.reset(seed=42)
        client = env.simulation.client_id
        body = env.obstacles.moving[0].body_id
        position, _ = p.getBasePositionAndOrientation(body, physicsClientId=client)
        raw = env.lidar.scan() / env.lidar.max_range
        self.assertFalse(np.allclose(first[10:108], raw))
        env.obstacles.update(1.5)
        moved, _ = p.getBasePositionAndOrientation(body, physicsClientId=client)
        self.assertGreater(np.linalg.norm(np.asarray(moved) - position), 0.01)
        second, _ = env.reset(seed=42)
        np.testing.assert_array_equal(first, second)
