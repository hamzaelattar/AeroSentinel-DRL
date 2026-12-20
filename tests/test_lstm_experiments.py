import tempfile
from threading import Barrier
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from gymnasium import spaces
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy

from agents.experiment_queue import best_checkpoint, ready_runs, wait_for_training
from agents.lidar_encoder import LidarEncoder
from agents.training import ROOT, _new_run, initialize_ppo_policy, read_yaml, write_yaml
from agents.training import retention_stages
from environment.curriculum import load_curriculum, training_distribution
from evaluation.evaluate import checkpoint_environment


class LstmExperimentTests(unittest.TestCase):
    def test_moving_warm_start_and_retention(self):
        job = read_yaml(ROOT / "configs/experiment_moving.yaml")
        config = read_yaml(ROOT / job["training_config"])
        stages, _, _ = load_curriculum(ROOT / "configs" / config["curriculum_file"])
        start = job["start_stage"]
        config["start_stage"] = start
        self.assertEqual(stages[start - 1].name, "slow_moving")
        self.assertEqual(config["avoidance_mode"], "monitor")
        self.assertEqual(config["curriculum_gate"]["consecutive_evaluations"], 1)
        probs = training_distribution(stages[:start], config["mix"])
        self.assertAlmostEqual(probs[-1], .8)
        self.assertAlmostEqual(probs[1], .12)
        retained = retention_stages(stages, start + 1, config)
        self.assertEqual([s.name for s in retained], ["navigation", "small_static", "slow_moving"])
        config["curriculum_gate"]["retention_before_start"] = ["normal_speed"]
        with self.assertRaises(ValueError):
            retention_stages(stages, start, config)
        del config["curriculum_gate"]["retention_before_start"]
        self.assertEqual(retention_stages(stages, start, config), stages[:start - 1])

    def test_motion_transfer_preserves_memory_and_allows_learning(self):
        def policy(size, **extra):
            return RecurrentActorCriticPolicy(
                spaces.Box(-1, 1, (size,)), spaces.Box(-1, 1, (4,)), lambda _: .0001,
                features_extractor_class=LidarEncoder, lstm_hidden_size=128,
                features_extractor_kwargs=dict(lidar_layers=[128, 64], navigation_layers=[32], **extra))

        torch.manual_seed(7)
        old = policy(110)
        new = policy(206, motion_layers=[128, 64])
        initialize_ppo_policy(new, old, motion=True)
        obs = torch.randn(5, 206)
        previous = old.extract_features(obs[:, :110])
        features = new.extract_features(obs)
        self.assertEqual(features.shape, (5, 160))
        torch.testing.assert_close(previous, features[:, :96])
        for attr in ("lstm_actor", "lstm_critic"):
            layer = getattr(new, attr)
            expected, _ = getattr(old, attr)(previous[:, None])
            actual, _ = layer(features[:, None])
            torch.testing.assert_close(actual, expected)
            actual.sum().backward(retain_graph=True)
            self.assertGreater(layer.weight_ih_l0.grad[:, 96:].abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            policy(110, motion_layers=[128, 64])

    def test_moving_obstacle_periods_and_braking_are_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = read_yaml(ROOT / "configs/lstm_extended.yaml")
            cfg.update(model_dir=tmp, log_dir=str(Path(tmp) / "logs"))
            run, settings = _new_run("recurrent_ppo", cfg, False, "run")
            self.assertEqual(settings["stage_timesteps"][1], 262144)
            env, _ = checkpoint_environment(run / "final.zip", 0, stage_number=8, scenario_run=run)
            try:
                self.assertFalse(env.avoidance.active)
                periods = []
                for seed in [10, 11, 10]:
                    env.reset(seed=seed)
                    periods.append([o.period_s for o in env.obstacles.moving])
                self.assertEqual(periods[0], periods[2])
                self.assertNotEqual(periods[0], periods[1])
                self.assertTrue(np.all((np.array(periods) >= 5.1) & (np.array(periods) <= 6.9)))
                env.avoidance.set_mode("active")
                self.assertTrue(env.avoidance.active)
                env.avoidance.set_mode("monitor")
                self.assertTrue(env.avoidance.enabled)
                self.assertFalse(env.avoidance.active)
            finally:
                env.close()

    def test_handoff_waits_and_does_not_train_after_failure(self):
        for state in ("completed", "curriculum_blocked", "failed", "paused"):
            statuses = [dict(timesteps=1, state=s) for s in ("running", "evaluating", state)]
            with patch("agents.experiment_queue.read", side_effect=statuses), patch("time.sleep") as sleep:
                if state in ("failed", "paused"):
                    with self.assertRaises(RuntimeError):
                        wait_for_training(Path("run"), 1)
                else:
                    wait_for_training(Path("run"), 1)
                self.assertEqual(sleep.call_count, 2)

    def test_parallel_launch_does_not_wait_for_ppo(self):
        started = Barrier(3, timeout=5)
        config = dict(parallel_training=True, runs=["encoder", "motion"], poll_seconds=1)

        def train(config, job, output):
            started.wait()
            return job

        with patch("agents.experiment_queue.wait_for_training", side_effect=lambda *_: started.wait()), \
                patch("agents.experiment_queue.train_job", side_effect=train):
            self.assertCountEqual(ready_runs(config, "ppo", None), ["ppo", "encoder", "motion"])

    def test_standalone_jobs_need_no_baseline_and_run_in_order(self):
        config = dict(parallel_training=False, runs=["motion", "encoder"])
        with patch("agents.experiment_queue.train_job", side_effect=lambda cfg, job, out: job):
            self.assertEqual(list(ready_runs(config, None, None)), config["runs"])

    def test_checkpoint_selection_uses_best_score_at_furthest_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "checkpoints").mkdir()
            selected = run / "checkpoints/stage_10_eval_000000200.zip"
            selected.touch()
            write_yaml(run / "curriculum_progress.yaml", [
                dict(stage=9, success_rate=1., mean_reward=90., timesteps=100),
                dict(stage=10, success_rate=.85, mean_reward=10., timesteps=200),
                dict(stage=10, success_rate=.4, mean_reward=20., timesteps=300)])
            self.assertEqual(best_checkpoint(run), selected)
