import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pybullet as p

from agents.training import ROOT, _evaluate_gate, read_yaml
from environment.curriculum import CurriculumDroneEnv, load_curriculum, training_distribution


class GeneralizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = read_yaml(ROOT / "configs/ppo_local_v2.yaml")
        cls.stages, cls.settings, cls.width = load_curriculum(ROOT / "configs/curriculum_v2.yaml")

    def env(self, stage, **kwargs):
        env = CurriculumDroneEnv(stage, self.settings, self.width, **kwargs)
        self.addCleanup(env.close)
        return env

    def test_validation_scenarios_are_replayable_and_do_not_skip_obstacles(self):
        env = self.env(self.stages[1], validation=True)
        shapes, offsets, starts, yaws, widths, along = [], [], set(), set(), set(), set()
        for i in range(10):
            obs, info = env.reset(seed=100000) if i == 0 else env.reset()
            self.assertEqual(info["city_seed"], 100000 + i)
            self.assertEqual(info["obstacle_count"], 1)
            start, end = list(env.mission.graph.edges)[0]
            direction = (np.array(end) - start) / np.linalg.norm(np.array(end) - start)
            lo, hi = np.array(p.getAABB(env.obstacles.static_ids[0], physicsClientId=env.simulation.client_id))
            centre = (lo[:2] + hi[:2]) / 2
            offsets.append(float((centre - start) @ [-direction[1], direction[0]]))
            along.add(round(float((centre - start) @ direction), 3))
            shapes.append([hi[0] - lo[0], hi[2]])
            starts.add(env.mission.start_position)
            yaws.add(obs[6])
            widths.add(env.mission.graph[start][end]["width"])
        np.testing.assert_allclose(offsets[:5], [-.65, -.325, 0, .325, .65], atol=1e-6)
        self.assertTrue(all(len(items) > 1 for items in [starts, yaws, widths, along]))
        self.assertTrue(np.all(np.ptp(shapes, axis=0) > 0))
        np.testing.assert_array_equal(obs, env.reset(seed=100009)[0])

    def test_all_stages_keep_waypoints_clear_and_physics_valid(self):
        for stage in self.stages:
            env = self.env(stage, validation=True)
            for seed in [100, 103, 107]:
                obs, info = env.reset(seed=seed)
                self.assertTrue(env.observation_space.contains(obs))
                self.assertEqual(info["obstacle_count"], stage.static_obstacles + stage.dynamic_obstacles)
                self.assertEqual(env.reference_speed, stage.reference_speed_m_s)
                for body in env.obstacles.static_ids + [o.body_id for o in env.obstacles.moving]:
                    lo, hi = np.array(p.getAABB(body, physicsClientId=env.simulation.client_id))
                    for leg in env.mission._patrol_legs:
                        for point in leg:
                            separation = np.linalg.norm(np.maximum(0, np.maximum(lo - point, point - hi)))
                            self.assertGreater(separation, env.drone.radius + env.mission.arrival_tolerance)
                self.assertFalse(any(env.step(np.zeros(4))[2:4]))
            env.close()

    def test_clear_street_and_mixing(self):
        stage = self.stages[1]
        clear = replace(stage, variation=dict(stage.variation, clear_probability=1.0))
        self.assertEqual(self.env(clear).reset(seed=4)[1]["obstacle_count"], 0)
        for i in range(2, len(self.stages) + 1):
            probs = training_distribution(self.stages[:i], self.cfg["mix"])
            self.assertAlmostEqual(probs[-1], .40)
            self.assertAlmostEqual(sum(probs[:-1]), .60)

    def test_retention_failure_prevents_promotion(self):
        def success(model, env, **kwargs):
            info = dict(is_success=True, coverage=1.0, waypoints_reached=2, end_reason="patrol_completed",
                        collision_type=None, risky_commands=0, safety_interventions=0)
            kwargs["callback"]({"done": True, "info": info}, {})
            return [20.0], [70]

        class Model:
            num_timesteps = 16384

        settings = dict(self.cfg, eval_episodes=1)
        history = [dict(stage=2, timesteps=8192, success_rate=1., streak=1, mean_reward=20.,
                        rewards=[20.], lengths=[70])]
        with tempfile.TemporaryDirectory() as tmp, patch("agents.training.evaluate_policy", success):
            for rate, expected in [(.6, False), (.8, True)]:
                with patch("agents.training._check_retention", return_value={"navigation":{"success_rate":rate}}):
                    record = _evaluate_gate(Model(), Mock(), settings, 123, 2, history,
                                            Path(tmp), Path(tmp))
                    self.assertEqual(record["passed"], expected)
                    self.assertEqual(record["streak"], 2 if expected else 0)
