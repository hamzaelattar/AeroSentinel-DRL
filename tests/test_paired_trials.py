import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from evaluation.paired_trials import WaypointOnly, compare, summarize


class PairedTrialTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "scenario"
        snapshot = self.run / "config"
        snapshot.mkdir(parents=True)
        configs = Path(__file__).resolve().parents[1] / "configs"
        for name in ("city", "drone", "rewards", "curriculum"):
            original = "curriculum_v2" if name == "curriculum" else name
            data = yaml.safe_load((configs / (original + ".yaml")).read_text(encoding="utf-8"))
            if name == "curriculum":
                data["stages"][0]["max_episode_steps"] = 1
            if name == "drone":
                data["flight"]["max_velocity_m_s"] = [1.7, 1.7, 1.5]
                data["flight"]["obstacle_avoidance"]["mode"] = "active"
            (snapshot / (name + ".yaml")).write_text(yaml.safe_dump(data), encoding="utf-8")
        (self.run / "run.yaml").write_text("settings: {stage_timesteps: [1]}\n", encoding="utf-8")
        self.policy = WaypointOnly()
        self.policy.observation_space = SimpleNamespace(shape=(110,))
        self.policy.action_space = SimpleNamespace(shape=(4,))

    def test_identical_environment_and_seeds_for_external_checkpoint(self):
        output = self.root / "test"
        checkpoint = self.root / "unrelated_run" / "policy.zip"
        with patch("evaluation.paired_trials.load_policy", return_value=(self.policy, "mock")):
            records = compare(self.run, 1, 12345, 2, output, [checkpoint])
        self.assertEqual(records, json.loads((output / "summary.json").read_text()))
        self.assertEqual(records[1]["paired_vs_baseline"]["both_failed"], 2)
        self.assertEqual(records[1]["checkpoint"], str(checkpoint.resolve()))
        for record in records:
            self.assertEqual(record["avoidance"], "monitor")
            self.assertEqual(record["max_speed_m_s"], 1.7)
            self.assertEqual(record["interventions"], 0)
            with (output / record["file"]).open() as stream:
                self.assertEqual([int(r["seed"]) for r in csv.DictReader(stream)], [12345, 12346])
        self.assertEqual((output / "baseline.csv").read_bytes(), (output / "model_01.csv").read_bytes())

    def test_one_arm_and_shape_check(self):
        with patch("evaluation.paired_trials.load_policy", return_value=(self.policy, "mock")) as load:
            records = compare(self.run / "config", 1, 100, 1, self.root / "a", only_baseline=True)
            load.assert_not_called()
            self.assertEqual(records[0]["arm"], "baseline")
            records = compare(self.run, 1, 100, 1, self.root / "b", ["policy.zip"], skip_baseline=True)
            self.assertEqual(len(records), 1)
            self.assertIsNone(records[0]["paired_vs_baseline"])
            self.policy.observation_space.shape = (206,)
            with self.assertRaisesRegex(ValueError, "110 inputs"):
                compare(self.run, 1, 100, 1, self.root / "c", ["bad.zip"], skip_baseline=True)

    def test_paired_counts_use_seed_and_preserve_failure_types(self):
        reasons = ["patrol_completed", "collision", "patrol_completed", "boundary", "stalled"]
        rows = [dict(seed=i, reason=r, success=r == "patrol_completed", coverage=.5,
                     collision="dynamic_obstacle" if r == "collision" else None,
                     recharges=0, interventions=0) for i, r in enumerate(reasons)]
        result = summarize(rows[::-1], {0: True, 1: True, 2: False, 3: False, 4: False})
        self.assertEqual(result["paired_vs_baseline"],
                         dict(both_success=1, model_only=1, baseline_only=1, both_failed=2))
        self.assertEqual(result["collision_types"], {"dynamic_obstacle": 1})
        self.assertEqual(result["boundary"], 1)
        self.assertEqual(result["stalls"], 1)
        self.assertEqual(result["success_rate"], .4)
