from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pybullet as p

from agents.training import ROOT, _new_run, practice_stages, read_yaml
from environment.curriculum import CurriculumDroneEnv, load_curriculum, training_distribution
from environment.obstacles import ObstacleField
from mission.mission_manager import MissionState


class Flight3DTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cfg = read_yaml(ROOT / "configs/lstm_3d.yaml")
        cfg.update(model_dir=tmp.name, log_dir=str(Path(tmp.name) / "logs"))
        run, cls.settings = _new_run("recurrent_ppo", cfg, False, "flight")
        cls.snapshot = run / "config"
        cls.stages, cls.obstacles, cls.width = load_curriculum(cls.snapshot / "curriculum.yaml")

    def env(self, stage):
        env = CurriculumDroneEnv(stage, self.obstacles, self.width, validation=True,
                                 drone_config_path=self.snapshot / "drone.yaml")
        self.addCleanup(env.close)
        return env

    def test_free_climb_and_patrol_arrival_but_docking_uses_altitude(self):
        env = self.env(self.stages[0])
        env.reset(seed=10)
        self.assertFalse(env.avoidance.active)
        self.assertEqual((env.min_altitude, env.max_altitude), (2., 8.))
        for _ in range(14):
            _, _, done, truncated, _ = env.step([0, 0, 1, 0])
            self.assertFalse(done or truncated)
        mission = env.mission
        self.assertGreater(mission.position[2], 6.5)
        self.assertAlmostEqual(env._command([0, 0, 0, 0])[2], 0.)
        self.assertAlmostEqual(env._command([0, 0, 1, 0])[2], 1.5)
        first = mission.target
        mission.update((*first[:2], 7.))
        self.assertNotEqual(mission.target, first)
        mission._begin_return(mission.safety.plan_return(mission.position, mission.current_street))
        self.assertLess(env._command([0, 0, 0, 0])[2], 0.)
        station = mission.charging_station.position
        while mission.target != station:
            mission.update(mission.target)
        self.assertEqual(mission.update((*station[:2], 7.)), MissionState.RETURN_TO_CHARGE)
        self.assertEqual(mission.update(station), MissionState.CHARGING)

    def test_trajectories_are_reproducible_and_stay_between_waypoints(self):
        for kind in sorted(ObstacleField.TRAJECTORIES):
            env = self.env(replace(self.stages[2], trajectories=[kind]))
            env.reset(seed=13)
            obstacle = env.obstacles.moving[0]
            self.assertEqual(obstacle.trajectory, kind)
            start, end = np.asarray(env.mission.current_street)
            axis = (end - start) / np.linalg.norm(end - start)
            across = np.array([-axis[1], axis[0]])
            times = np.linspace(0, obstacle.period_s, 65)
            points = np.array([obstacle.position(t) for t in times])
            along = (points[:, :2] - start) @ axis
            lateral = (points[:, :2] - start) @ across
            self.assertGreater(along.min(), 8 + env.mission.arrival_tolerance + env.drone.radius)
            self.assertLess(along.max(), 16 - env.mission.arrival_tolerance - env.drone.radius)
            self.assertEqual(bool(np.ptp(points[:, 2]) > .1), kind == "vertical")
            self.assertEqual(bool(np.ptp(lateral) > .1), kind in ("crossing", "diagonal", "weave"))
            self.assertEqual(bool(np.ptp(along) > .1), kind in ("head_on", "parallel", "diagonal", "weave"))
            if kind in ("parallel", "head_on"):
                t = 12 / env.reference_speed
                change = obstacle.position(t + .01) - obstacle.position(t - .01)
                self.assertEqual(bool(change[:2] @ axis > 0), kind == "parallel")
            env.obstacles.update(times[10])
            actual, _ = p.getBasePositionAndOrientation(obstacle.body_id, physicsClientId=env.simulation.client_id)
            np.testing.assert_allclose(actual, points[10])
            env.reset(seed=13)
            self.assertEqual(env.obstacles.moving[0], obstacle)
            env.close()

    def test_dynamic_practice_does_not_change_validation(self):
        mix = self.settings["mix"]
        tasks = practice_stages(self.stages, 1, mix)
        self.assertEqual(tasks[-1].name, "free_altitude")
        self.assertEqual(sum(t.dynamic_obstacles for t in tasks[:-1]), 4)
        self.assertAlmostEqual(training_distribution(tasks, mix)[-1], .75)
        for i in range(1, 10):
            tasks = practice_stages(self.stages, i, mix)
            self.assertEqual(len(tasks), len(set(t.name for t in tasks)))
            self.assertAlmostEqual(sum(training_distribution(tasks, mix)), 1.)
        for stage in self.stages:
            env = self.env(stage)
            obs, info = env.reset(seed=15)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(info["obstacle_count"], stage.static_obstacles + stage.dynamic_obstacles)
            env.close()
