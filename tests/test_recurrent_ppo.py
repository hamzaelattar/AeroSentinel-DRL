import tempfile
import unittest
from pathlib import Path

import numpy as np

from agents.training import ROOT, _new_run, _resume_run, _settings_for_run, read_yaml
from environment.curriculum import load_curriculum
from evaluation.evaluate import checkpoint_environment, episode_predictor
from sb3_contrib import RecurrentPPO


class RecurrentPPOTests(unittest.TestCase):
    def setUp(self):
        self.config = read_yaml(ROOT / "configs" / "recurrent_ppo.yaml")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config["model_dir"] = str(Path(folder.name) / "models")
        self.config["log_dir"] = str(Path(folder.name) / "logs")

    def test_snapshot_preserves_original_scenarios_and_seed_offsets(self):
        original, _, _ = load_curriculum(ROOT / "configs" / "curriculum.yaml")
        run, settings = _new_run("recurrent_ppo", self.config, False, "snapshot")
        stages, _, _ = load_curriculum(run / "config" / "curriculum.yaml")
        self.assertEqual(len(stages), len(original) + 2)
        idx = next(i for i, stage in enumerate(stages) if stage.name == "dynamic_obstacles")
        self.assertEqual([s.obstacle_period_s for s in stages[idx-2:idx]], [9.0, 7.5])
        for number, stage in enumerate(original, 1):
            self.assertEqual(settings["stage_seed_offsets"][stages.index(stage)], number)
        self.assertEqual(sum(settings["stage_timesteps"]), settings["total_timesteps"])
        self.assertEqual(read_yaml(run / "config" / "drone.yaml")["flight"]["obstacle_avoidance"]["mode"],
                         "monitor")

    def test_previous_algorithms_keep_their_policy_and_curriculum(self):
        for algorithm in ("ppo", "sac"):
            config = read_yaml(ROOT / "configs" / f"{algorithm}.yaml")
            config.update(model_dir=self.config["model_dir"], log_dir=self.config["log_dir"])
            run, settings = _new_run(algorithm, config, False, algorithm)
            self.assertEqual(settings["policy"], "MlpPolicy")
            for name in ("drone.yaml", "curriculum.yaml"):
                self.assertEqual(read_yaml(run / "config" / name), read_yaml(ROOT / "configs" / name))

    def test_wrong_policy_and_singleton_minibatch_are_rejected(self):
        with self.assertRaises(ValueError):
            _settings_for_run(self.config, False, "ppo")
        self.config["hyperparameters"]["batch_size"] = 3  # 1024 % 3 leaves one sample.
        with self.assertRaises(ValueError):
            _settings_for_run(self.config, False, "recurrent_ppo")

    def test_replay_carries_memory_and_resets_for_a_new_episode(self):
        run, settings = _new_run("recurrent_ppo", self.config, True, "memory")
        checkpoint = run / "checkpoints" / "example.zip"
        env, _ = checkpoint_environment(checkpoint, 0)
        self.addCleanup(env.close)
        model = RecurrentPPO(settings["policy"], env, seed=settings["seed"], device="cpu",
                             **settings["hyperparameters"])
        self.assertIsNot(model.policy.lstm_actor, model.policy.lstm_critic)
        observation, _ = env.reset(seed=123)
        model.save(checkpoint)
        with self.assertRaises(ValueError):
            _resume_run("ppo", checkpoint)
        restored = RecurrentPPO.load(checkpoint, device="cpu")
        predict = episode_predictor(restored)
        first = predict(observation)
        second = predict(observation)
        self.assertEqual(first.shape, (4,))
        self.assertFalse(np.allclose(first, second))
        _, memory = model.predict(observation, deterministic=True)
        expected, _ = model.predict(observation, state=memory, deterministic=True)
        np.testing.assert_allclose(second, expected)
        np.testing.assert_allclose(episode_predictor(restored)(observation), first)
