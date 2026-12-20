"""Regression tests for the opt-in recurrent fine-tuning configuration."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from gymnasium import spaces
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy

from agents.lidar_encoder import LidarEncoder
from agents.training import ROOT, _new_run, initialize_actor, read_yaml
from environment.rewards import RewardCalculator
from evaluation.evaluate import checkpoint_environment


class RepairTests(unittest.TestCase):
    def test_transfer_keeps_actions_and_memory_but_leaves_critic_fresh(self):
        def make_policy(shared):
            return RecurrentActorCriticPolicy(
                spaces.Box(-1, 1, (110,)), spaces.Box(-1, 1, (4,)), lambda _: 0.0001,
                features_extractor_class=LidarEncoder, lstm_hidden_size=32,
                features_extractor_kwargs=dict(lidar_layers=[32], navigation_layers=[16]),
                share_features_extractor=shared)

        torch.manual_seed(7)
        old, new = make_policy(True), make_policy(False)
        critic = [new.vf_features_extractor, new.lstm_critic, new.mlp_extractor.value_net, new.value_net]
        before = [p.clone() for module in critic for p in module.parameters()]
        with torch.no_grad():
            old.log_std.fill_(-0.3)
        initialize_actor(new, old)
        torch.testing.assert_close(old.log_std, new.log_std)
        for initial, actual in zip(before, (p for module in critic for p in module.parameters())):
            torch.testing.assert_close(initial, actual)
        old_state = new_state = None
        for obs in np.random.default_rng(9).uniform(-1, 1, (5, 110)).astype(np.float32):
            action, old_state = old.predict(obs, state=old_state, deterministic=True)
            copied, new_state = new.predict(obs, state=new_state, deterministic=True)
            np.testing.assert_allclose(action, copied)
            np.testing.assert_allclose(old_state, new_state)
        with self.assertRaises(ValueError):
            initialize_actor(old, new)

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
            config = read_yaml(ROOT / "configs/lstm_repair.yaml")
            config.update(model_dir=tmp, log_dir=str(Path(tmp) / "logs"))
            run, _ = _new_run("recurrent_ppo", config, False, "trial",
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
