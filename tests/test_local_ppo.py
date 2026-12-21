"""Tests for the local PPO V2 and the isolated pretraining step."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from gymnasium import spaces

from agents.lidar_encoder import LocalLidarEncoder
from agents.pretrain_local import pretrain
from agents.training import ROOT, _new_run, read_yaml, write_yaml
from environment.rewards import RewardCalculator
from evaluation.evaluate import BEST_MODEL, checkpoint_environment, load_policy


class LocalPpoTests(unittest.TestCase):
    def test_feature_order_and_vertical_beams(self):
        space = spaces.Box(-1, 1, (110,))
        encoder = LocalLidarEncoder(space, 0.10, 0.05)
        data = torch.ones((6, 110))
        data[:, :10] = 0
        data[:, 108:] = 0
        for row, ray in enumerate([0, 32, 64, 96, 97]):
            data[row, 10 + ray] = 0.075
        expected = torch.tensor([[1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1],
                                 [1, 0, 1, 0], [1, 0, 0, 1], [0, 0, 0, 0]]) * 0.5
        torch.testing.assert_close(encoder(data), expected)
        with self.assertRaises(ValueError):
            LocalLidarEncoder(space, 0.10, 0.2)

    def test_pretrain_and_reload_with_real_config_and_short_episodes(self):
        # Exercise normal configuration validation, including the stage 6 retention settings.
        cfg = read_yaml(ROOT / "configs/ppo_local_v2.yaml")
        cfg["pretrain"].update(generations=1, population=2, elite=1, max_steps=3)
        with tempfile.TemporaryDirectory() as tmp:
            cfg.update(model_dir=tmp, log_dir=str(Path(tmp) / "logs"))
            source = Path(tmp) / "config.yaml"
            write_yaml(source, cfg)
            pretrain(source, "trial")
            run = Path(tmp) / "trial"
            self.assertEqual(read_yaml(run / "pretraining.yaml")[0]["steps"], 36)
            saved = read_yaml(run / "run.yaml")["settings"]
            self.assertEqual(saved["avoidance_mode"], "monitor")
            self.assertEqual(saved["device"], "cpu")
            self.assertIn("curriculum_gate", read_yaml(source))
            model, algorithm = load_policy(run / "checkpoints/initial.zip")
            self.assertEqual(algorithm, "ppo")
            self.assertEqual(model.observation_space.shape, (110,))
            correction, _ = model.predict(np.ones(110, dtype=np.float32), deterministic=True)
            np.testing.assert_allclose(correction, np.zeros(4))

    def test_saved_policy_on_known_city_and_block(self):
        model, _ = load_policy(BEST_MODEL)
        self.assertEqual(model.num_timesteps, 8192)
        self.assertEqual(model.observation_space.shape, (110,))
        self.assertEqual(model.action_space.shape, (4,))
        for stage, seed, scenario, count in ((8, 995000, None, 3), (10, 920000, ROOT / "configs", 7)):
            env, _ = checkpoint_environment(BEST_MODEL, model.num_timesteps, stage_number=stage,
                                            scenario_run=scenario)
            try:
                obs, info = env.reset(seed=seed)
                self.assertEqual(info["obstacle_count"], count)
                self.assertEqual(env.avoidance.mode, "monitor")
                self.assertAlmostEqual(env.residual_limits[2], 3.0)
                correction, _ = model.predict(obs, deterministic=True)
                self.assertTrue(env.action_space.contains(correction))
                for sign in (-1, 1):
                    command = env._command(np.full(4, sign))
                    self.assertLessEqual(np.linalg.norm(command[:2]), 2.0 + 1e-7)
                    self.assertAlmostEqual(command[2], sign * 1.5)
                    self.assertLessEqual(abs(command[3]), 0.8)
            finally:
                env.close()

    def test_scaled_components_and_soft_altitude_cost(self):
        rewards = RewardCalculator(ROOT / "configs/rewards_repair.yaml")
        data = dict(previous_position=(0, 0, 5), current_position=(0, 0, 6.5),
                    waypoint=(1, 0, 5), completed_patrols=0, elapsed_seconds=0.2)
        total, parts = rewards.compute(**data, collision=True, dangerous_speed=0.5)
        self.assertAlmostEqual(parts["altitude"], -2 * 1.0**2 * 0.2 * 0.01)
        self.assertAlmostEqual(parts["dangerous_speed"], -55 * 0.5 * 0.2 * 0.01)
        self.assertAlmostEqual(parts["collision"], -1.5)
        self.assertAlmostEqual(sum(parts.values()), total)
        data["current_position"] = (0, 0, 5.5)
        self.assertEqual(rewards.compute(**data)[1]["altitude"], 0)
        data["waypoint"] = None
        self.assertEqual(rewards.compute(**data)[1]["altitude"], 0)

    def test_monitor_penalizes_risk_without_braking_in_isolated_snapshot(self):
        original = read_yaml(ROOT / "configs/drone.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            config = read_yaml(ROOT / "configs/ppo_local_v2.yaml")
            config.update(model_dir=tmp, log_dir=str(Path(tmp) / "logs"))
            run, _ = _new_run(config, False, "trial",
                              start_stage=6, initial_checkpoint="initial.zip")
            self.assertEqual(original, read_yaml(ROOT / "configs/drone.yaml"))
            env, _ = checkpoint_environment(run / "run.yaml", 0, stage_number=6)
            try:
                env.reset(seed=980001)
                self.assertEqual(env.avoidance.mode, "monitor")
                self.assertEqual(env.observation_space.shape, (110,))
                action = np.zeros(4, dtype=np.float32)
                expected = env._command(action)
                self.assertAlmostEqual(np.linalg.norm(expected[:2]), 2.0)
                direction = expected[:3] / np.linalg.norm(expected[:3])
                env.avoidance.record(0, [direction], [0.6], env.lidar.max_range)
                _, _, _, _, info = env.step(action)
                self.assertEqual(info["safety_interventions"], 0)
                self.assertLess(info["reward_components"]["dangerous_speed"], 0)
                np.testing.assert_allclose(env.last_command, expected)
            finally:
                env.close()
