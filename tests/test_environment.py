import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pybullet as p
import yaml

from environment.drone_env import DroneEnv
from mission.mission_manager import MissionState


class DroneEnvTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.config_path = Path(self.directory.name) / "drone.yaml"
        default = Path(__file__).resolve().parents[1] / "configs" / "drone.yaml"
        self.settings = yaml.safe_load(default.read_text(encoding="utf-8"))
        self.settings["environment"]["physics_steps_per_action"] = 2

    def make_env(self, render_mode=None):
        self.config_path.write_text(yaml.safe_dump(self.settings), encoding="utf-8")
        env = DroneEnv(render_mode=render_mode, drone_config_path=self.config_path)
        self.addCleanup(env.close)
        env.reset(seed=42)
        return env

    def move_body(self, env, position):
        """Place the test body at a known point to exercise an event deterministically."""
        client = env.simulation.client_id
        p.resetBasePositionAndOrientation(env.drone.body_id, position, (0, 0, 0, 1), physicsClientId=client)
        p.resetBaseVelocity(env.drone.body_id, (0, 0, 0), (0, 0, 0), physicsClientId=client)

    def arrive_at_target(self, env):
        self.move_body(env, env.mission.target)
        return env.step(np.zeros(4, dtype=np.float32))

    def test_seeded_reset_spaces_and_clean_close(self):
        env = self.make_env()
        self.assertEqual(env.action_space.shape, (4,))
        self.assertEqual(env.observation_space.shape, (110,))
        np.testing.assert_array_equal(env.action_space.low, -1)
        np.testing.assert_array_equal(env.action_space.high, 1)

        first, info = env.reset(seed=123)
        first_map = env.city["height_map"].copy()
        self.assertEqual(info["city_seed"], 123)
        observation, _ = env.reset(seed=123)
        np.testing.assert_array_equal(observation, first)
        np.testing.assert_array_equal(env.city["height_map"], first_map)
        self.assertTrue(env.observation_space.contains(observation))

        _, info = env.reset(seed=123, options={"city_seed": 42})
        self.assertEqual(info["city_seed"], 42)
        client = env.simulation.client_id
        env.close()
        env.close()
        self.assertFalse(p.isConnected(physicsClientId=client))
        with self.assertRaises(gym.error.ResetNeeded):
            env.step(np.zeros(4, dtype=np.float32))

    def test_actions_are_clipped_and_scaled_to_physical_limits(self):
        self.settings["flight"]["navigation"] = "direct"
        env = self.make_env()
        with patch.object(env.drone, "apply_velocity_control", wraps=env.drone.apply_velocity_control) as control:
            observation, reward, terminated, truncated, info = env.step(np.array((2, -2, 0.5, -1)))
        self.assertEqual(control.call_count, 2)
        for call in control.call_args_list:
            np.testing.assert_allclose(call.args, (3, -3, 0.75, -0.8))
        self.assertTrue(env.observation_space.contains(observation))
        self.assertIsInstance(reward, float)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertAlmostEqual(info["elapsed_seconds"], 2 * env.physics_timestep)
        self.assertAlmostEqual(sum(info["reward_components"].values()), reward)
        with self.assertRaises(ValueError):
            env.step(np.array((0, 0, np.nan, 0)))

    def test_monitor_records_risk_without_changing_control_or_reward(self):
        guard = self.settings["flight"]["obstacle_avoidance"]
        guard["mode"] = "disabled"
        baseline = self.make_env()
        action = np.zeros(4)
        expected = baseline._command(action)
        obs, reward, *_ = baseline.step(action)

        guard["mode"] = "monitor"
        env = self.make_env()
        # Place a synthetic LiDAR return directly on the reference path.
        direction = expected[:3] / np.linalg.norm(expected[:3])
        env.avoidance.record(0, [direction], [0.6], env.lidar.max_range)
        observed, actual_reward, _, _, info = env.step(action)
        self.assertGreater(info["safety_risk"], 0)
        self.assertEqual(info["risky_commands"], 1)
        self.assertEqual(info["safety_interventions"], 0)
        np.testing.assert_allclose(env.last_requested_command, expected)
        np.testing.assert_allclose(env.last_command, expected)
        np.testing.assert_allclose(observed, obs)
        self.assertAlmostEqual(actual_reward, reward)
        _, info = env.reset(seed=42)
        self.assertEqual(info["risky_commands"], 0)

    def test_stall_terminates_without_repeated_penalty(self):
        self.settings["flight"]["navigation"] = "direct"
        self.settings["environment"]["stall_timeout_s"] = 0.01
        env = self.make_env()
        _, _, terminated, truncated, _ = env.step(np.zeros(4))
        self.assertFalse(terminated or truncated)
        _, _, terminated, truncated, info = env.step(np.zeros(4))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["end_reason"], "stalled")
        self.assertEqual(info["reward_components"]["stall"], -25)

    def test_time_limit_truncates_and_reset_recovers(self):
        self.settings["environment"]["max_episode_steps"] = 2
        env = self.make_env()
        _, _, terminated, truncated, _ = env.step(np.zeros(4))
        self.assertFalse(terminated)
        self.assertFalse(truncated)

        _, _, terminated, truncated, info = env.step(np.zeros(4))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["end_reason"], "time_limit")
        with self.assertRaises(gym.error.ResetNeeded):
            env.step(np.zeros(4))

        env.reset(seed=42)
        self.assertEqual(env.episode_steps, 0)
        _, _, terminated, truncated, _ = env.step(np.zeros(4))
        self.assertFalse(terminated)
        self.assertFalse(truncated)

    def test_collision_terminates_and_is_penalized_once(self):
        self.settings["environment"]["max_episode_steps"] = 1
        env = self.make_env()
        building = env.city["buildings"][0]
        self.move_body(env, (building["x"], building["y"], building["height"] / 2))
        observation, _, terminated, truncated, info = env.step(np.zeros(4))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["end_reason"], "collision")
        self.assertEqual(info["reward_components"]["collision"], -150)
        self.assertTrue(env.observation_space.contains(observation))

    def test_boundary_violation_terminates(self):
        env = self.make_env()
        self.move_body(env, (-0.5, env.mission.position[1], 5))
        _, _, terminated, truncated, info = env.step(np.zeros(4))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["end_reason"], "boundary")
        self.assertEqual(info["reward_components"]["boundary"], -50)

    def test_energy_exhaustion_terminates(self):
        env = self.make_env()
        battery = env.mission.battery
        battery.consume(battery.remaining_range)
        _, _, terminated, truncated, info = env.step(np.array((1, 0, 0, 0)))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["end_reason"], "energy_depleted")
        self.assertEqual(info["remaining_energy_wh"], 0)

    def test_patrol_waypoint_bonus_once_and_successful_cycle_termination(self):
        self.settings["battery"]["capacity_wh"] = 100
        env = self.make_env()
        _, _, terminated, truncated, info = self.arrive_at_target(env)
        self.assertFalse(terminated or truncated)
        self.assertEqual(info["reward_components"]["waypoint"], 25)

        _, _, terminated, truncated, info = env.step(np.zeros(4))
        self.assertFalse(terminated or truncated)
        self.assertEqual(info["reward_components"]["waypoint"], 0)

        for _ in range(500):
            _, _, terminated, truncated, info = self.arrive_at_target(env)
            self.assertFalse(truncated)
            if terminated:
                break
        self.assertTrue(terminated)
        self.assertEqual(info["end_reason"], "patrol_completed")
        self.assertTrue(info["is_success"])
        self.assertEqual(info["completed_patrols"], 1)
        self.assertEqual(info["coverage"], 1)
        self.assertEqual(info["reward_components"]["patrol"], 100)

    def test_recharge_and_resume_remain_inside_the_episode(self):
        self.settings["battery"]["initial_energy_wh"] = 3.5
        self.settings["mission"]["charging_power_w"] = 3600000
        self.settings["environment"]["physics_steps_per_action"] = 1
        env = self.make_env()

        for _ in range(20):
            if env.mission.state == MissionState.RETURN_TO_CHARGE:
                break
            _, _, terminated, truncated, _ = self.arrive_at_target(env)
            self.assertFalse(terminated or truncated)
        self.assertEqual(env.mission.state, MissionState.RETURN_TO_CHARGE)
        cursor = (env.mission.patrol_edge_index, env.mission.patrol_waypoint_index)
        coverage = env.mission.coverage

        for _ in range(100):
            if env.mission.state == MissionState.CHARGING:
                break
            _, _, terminated, truncated, _ = self.arrive_at_target(env)
            self.assertFalse(terminated or truncated)
        self.assertEqual(env.mission.state, MissionState.CHARGING)
        docked_position = env.mission.position
        energy = env.mission.battery.remaining_energy

        for _ in range(30):
            if env.mission.state == MissionState.RESUME_PATROL:
                break
            _, _, terminated, truncated, info = env.step(np.ones(4))
            self.assertFalse(terminated or truncated)
            self.assertEqual(info["reward_components"]["energy"], 0)
            np.testing.assert_allclose(env.mission.position, docked_position, atol=1e-6)
        self.assertEqual(env.mission.state, MissionState.RESUME_PATROL)
        self.assertGreater(env.mission.battery.remaining_energy, energy)

        for _ in range(100):
            if env.mission.state == MissionState.PATROL:
                break
            _, _, terminated, truncated, info = self.arrive_at_target(env)
            self.assertFalse(terminated or truncated)
            self.assertEqual(info["reward_components"]["waypoint"], 0)
        self.assertEqual(env.mission.state, MissionState.PATROL)
        self.assertEqual((env.mission.patrol_edge_index, env.mission.patrol_waypoint_index), cursor)
        self.assertEqual(env.mission.coverage, coverage)

    def test_rgb_array_render_and_independent_clients(self):
        env = self.make_env(render_mode="rgb_array")
        second = self.make_env()
        other_client = second.simulation.client_id
        other_position = second.mission.position
        self.assertNotEqual(env.simulation.client_id, other_client)

        frame = env.render()
        self.assertEqual(frame.shape, (480, 640, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertGreater(frame.max(), frame.min())
        env.step(np.array((1, 0, 0, 0)))
        self.assertEqual(second.mission.position, other_position)
        env.close()
        self.assertTrue(p.isConnected(physicsClientId=other_client))

    def test_standard_environment_checkers(self):
        from gymnasium.utils.env_checker import check_env as gym_check
        from stable_baselines3.common.env_checker import check_env as sb3_check

        env = self.make_env()
        gym_check(env, skip_render_check=True)
        sb3_check(env, warn=True)
