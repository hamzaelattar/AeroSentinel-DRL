"""Tests for the optional short-range PPO and the isolated pretraining step."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from gymnasium import spaces

from agents.lidar_encoder import LocalLidarEncoder
from agents.pretrain_local import pretrain
from agents.training import ROOT, _new_run, read_yaml, write_yaml
from evaluation.evaluate import checkpoint_environment, load_policy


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
        cfg = read_yaml(ROOT / "configs/ppo_local.yaml")
        cfg["pretrain"].update(generations=1, population=2, elite=1, max_steps=3)
        with tempfile.TemporaryDirectory() as tmp:
            cfg.update(model_dir=tmp, log_dir=str(Path(tmp) / "logs"))
            source = Path(tmp) / "config.yaml"
            write_yaml(source, cfg)
            pretrain(source, "trial")
            run = Path(tmp) / "trial"
            self.assertEqual(read_yaml(run / "pretraining.yaml")[0]["steps"], 24)
            saved = read_yaml(run / "run.yaml")["settings"]
            self.assertEqual(saved["avoidance_mode"], "monitor")
            self.assertEqual(saved["device"], "cpu")
            self.assertIn("curriculum_gate", read_yaml(source))
            model, algorithm = load_policy(run / "checkpoints/initial.zip")
            self.assertEqual(algorithm, "ppo")
            self.assertEqual(model.observation_space.shape, (110,))
            correction, _ = model.predict(np.ones(110, dtype=np.float32), deterministic=True)
            np.testing.assert_allclose(correction, np.zeros(4))

    def test_larger_vertical_correction_keeps_limits_and_zero_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            commands = []
            for name in ("ppo_local", "ppo_local_v2"):
                cfg = read_yaml(ROOT / f"configs/{name}.yaml")
                cfg.update(model_dir=tmp, log_dir=str(Path(tmp) / "logs"))
                run, _ = _new_run("ppo", cfg, False, name, start_stage=6, initial_checkpoint="init.zip")
                env, _ = checkpoint_environment(run / "run.yaml", 0, stage_number=8)
                try:
                    env.reset(seed=1234)
                    commands.append(env._command(np.zeros(4)))
                    for sign in (-1, 1):
                        command = env._command(np.full(4, sign))
                        self.assertLessEqual(np.linalg.norm(command[:2]), 2.0 + 1e-7)
                        self.assertAlmostEqual(command[2], sign * 1.5)
                        self.assertLessEqual(abs(command[3]), 0.8)
                finally:
                    env.close()
            np.testing.assert_allclose(*commands)
