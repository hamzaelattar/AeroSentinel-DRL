from pathlib import Path
import tempfile
import unittest

import numpy as np
import pybullet as p
import torch
import yaml

from agents.training import ROOT, initialize_ppo_policy, read_yaml
from environment.curriculum import CurriculumDroneEnv, load_curriculum
from environment.drone_env import DroneEnv
from environment.lidar_motion import LidarMotion
from environment.sensors import _level_rays
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.settings = read_yaml(ROOT / "configs/ppo_motion.yaml")["motion"]
        self.motion = LidarMotion(**self.settings)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = Path(folder.name) / "drone.yaml"
        drone = read_yaml(ROOT / "configs/drone.yaml")
        drone["observations"]["motion"] = self.settings
        self.config.write_text(yaml.safe_dump(drone), encoding="utf-8")

    def test_ego_translation_stationary_target_and_wraparound(self):
        directions = _level_rays()
        for i in range(7):
            position = np.array([i * 0.1, 0, 5])
            ranges = np.full(98, 30.)
            indices = [31, 0, 1]
            ranges[indices] = (3 - position[0]) / directions[indices, 0]
            features = self.motion.update(i / 10, position, directions, ranges, 30)
            np.testing.assert_allclose(features, 0, atol=1e-6)
            self.assertEqual(len(self.motion.tracks), 1)

    def test_yaw_change_tracks_a_fixed_point_in_world_coordinates(self):
        # Rotate the sensor by one beam each scan. The same wall point moves
        # between bins even though its world position does not change.
        for i in range(7):
            directions = _level_rays()
            directions[:32] = np.roll(directions[:32], -i, axis=0)
            ranges = np.full(98, 30.)
            ranges[-i % 32] = 4.0
            result = self.motion.update(i / 10, np.zeros(3), directions, ranges, 30)
            np.testing.assert_allclose(result, 0, atol=1e-6)
        self.assertEqual(len(self.motion.tracks[0]), 7)

    def test_signed_motion_spread_and_missing_returns(self):
        for sign in (1, -1):
            self.motion.reset()
            for i in range(7):
                ranges = np.full(98, 30.)
                ranges[8] = 3 + i * .1 * sign
                f = self.motion.update(i * .1, np.zeros(3), _level_rays(), ranges, 30).reshape(32, 3)
            # 1 m/s sideways and standard deviation of 0.20 m over seven scans.
            np.testing.assert_allclose(f[8], [0, sign / 2.5, .2 / .5], atol=1e-6)
            self.assertTrue(np.all(self.motion.update(.7, np.zeros(3), _level_rays(), np.full(98, 30.), 30) == 0))
            self.assertEqual(len(self.motion.tracks), 0)

    def test_real_raycast_moving_and_static_with_ego_motion(self):
        stages, obstacles, width = load_curriculum(ROOT / "configs/curriculum.yaml")
        env = CurriculumDroneEnv(stages[1], obstacles, width, drone_config_path=self.config)
        self.addCleanup(env.close)
        for speed in (0., 1., -1.):
            env.reset(seed=42)
            body = env.obstacles.static_ids[0]
            client = env.simulation.client_id
            (x, y, z), orientation = p.getBasePositionAndOrientation(body, physicsClientId=client)
            env.motion.reset()
            for i in range(7):
                # The drone advances 0.6 m while observing a crossing post.
                p.resetBasePositionAndOrientation(body, (x, y + speed * (i - 3) / 10, z), orientation,
                                                  physicsClientId=client)
                p.resetBasePositionAndOrientation(env.drone.body_id, (x - 2.4 + i * .1, y, 5), orientation,
                                                  physicsClientId=client)
                env.physics_steps = i * env.physics_steps_per_action
                value = env._observe()[110:].reshape(32, 3)[0]
            if speed:
                self.assertGreater(speed * value[1], .16)
                self.assertGreater(value[2], .12)
            else:
                np.testing.assert_allclose(value, 0, atol=1e-5)
        first, _ = env.reset(seed=15)
        self.assertTrue(np.all(first[110:] == 0))

    def test_transfer_preserves_actor_critic_and_motion_weights_can_learn(self):
        old_env = DroneEnv()
        env = DroneEnv(drone_config_path=self.config)
        self.addCleanup(old_env.close)
        self.addCleanup(env.close)
        check_env(env, warn=True)
        self.assertEqual(env.observation_space.shape, (206,))
        old = PPO("MlpPolicy", old_env, n_steps=8, batch_size=4, device="cpu").policy
        new = PPO("MlpPolicy", env, n_steps=8, batch_size=4, device="cpu").policy
        initialize_ppo_policy(new, old, motion=True)
        obs = torch.rand(8, 206)
        old_actions, old_values, _ = old(obs[:, :110], deterministic=True)
        new_actions, new_values, _ = new(obs, deterministic=True)
        torch.testing.assert_close(old_actions, new_actions)
        torch.testing.assert_close(old_values, new_values)
        (new_actions.sum() + new_values.sum()).backward()
        for branch in (new.mlp_extractor.policy_net, new.mlp_extractor.value_net):
            self.assertGreater(float(branch[0].weight.grad[:, 110:].abs().sum()), 0)

    def test_invalid_settings(self):
        with self.assertRaises(ValueError):
            LidarMotion(**dict(self.settings, history_size=1))
