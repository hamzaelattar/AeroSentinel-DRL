from math import fsum, isfinite
from pathlib import Path

import gymnasium as gym
import numpy as np
import pybullet as p
import yaml

from environment.city_generator import generate_city
from environment.drone import Drone
from environment.observations import OBSERVATION_SIZE, ObservationBuilder
from environment.rewards import RewardCalculator
from environment.sensors import Lidar3D
from environment.simulation import CitySimulation
from mission.mission_manager import MissionManager, MissionState
from planning.patrol_planner import plan_patrol


ROOT = Path(__file__).resolve().parents[1]


class DroneEnv(gym.Env):
    """Gymnasium environment for continuous velocity control and street patrol."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, render_mode=None, city_config_path=None, drone_config_path=None, rewards_config_path=None):
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render mode: {render_mode!r}")
        self.render_mode = render_mode
        self.city_config_path = ROOT / "configs" / "city.yaml" if city_config_path is None else city_config_path
        self.drone_config_path = ROOT / "configs" / "drone.yaml" if drone_config_path is None else drone_config_path
        with open(self.drone_config_path, encoding="utf-8") as file:
            config = yaml.safe_load(file)

        flight = config["flight"]
        settings = config["environment"]
        velocity_limits = np.asarray(flight["max_velocity_m_s"], dtype=float)
        if velocity_limits.shape != (3,):
            raise ValueError("Configure three velocity limits for vx, vy and vz.")
        self.action_limits = np.append(velocity_limits, flight["max_yaw_rate_rad_s"])
        if not np.all(np.isfinite(self.action_limits)) or np.any(self.action_limits <= 0):
            raise ValueError("Action limits must be finite and positive.")

        self.min_altitude = flight["min_altitude_m"]
        self.max_altitude = flight["max_altitude_m"]
        patrol_altitude = config["mission"]["patrol_altitude_m"]
        if not (0 <= self.min_altitude <= patrol_altitude <= self.max_altitude
                and self.min_altitude < self.max_altitude and isfinite(self.max_altitude)):
            raise ValueError("Flight altitude limits must contain the patrol altitude.")

        self.physics_timestep = settings["physics_timestep_s"]
        self.physics_steps_per_action = settings["physics_steps_per_action"]
        self.max_episode_steps = settings["max_episode_steps"]
        self.patrol_cycles = settings["patrol_cycles"]
        if not isfinite(self.physics_timestep) or self.physics_timestep <= 0:
            raise ValueError("The physics timestep must be finite and positive.")
        for value in (self.physics_steps_per_action, self.max_episode_steps, self.patrol_cycles):
            if type(value) is not int or value <= 0:
                raise ValueError("Physics steps, episode steps and patrol cycles must be positive integers.")

        self.station_indices = settings["station_indices"]
        if not self.station_indices:
            raise ValueError("Configure at least one charging station.")
        self.metadata = {**self.metadata, "render_fps": max(1, round(1 / (self.physics_timestep * self.physics_steps_per_action)))}

        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(OBSERVATION_SIZE,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observations = ObservationBuilder.from_config(self.city_config_path, self.drone_config_path)
        self.rewards = RewardCalculator(rewards_config_path)

        self.simulation = None
        self.drone = None
        self.lidar = None
        self.mission = None
        self.city = None
        self._needs_reset = True

    def _station_nodes(self, city):
        # Stations are specified by street indices so they follow the generated city.
        return tuple(
            (city["x_streets"][x][0], city["y_streets"][y][0])
            for x, y in self.station_indices
        )

    def _create_city(self):
        return generate_city(seed=self.city_seed, config_path=self.city_config_path)

    def _create_mission(self):
        graph = self.city["graph"]
        stations = self._station_nodes(self.city)
        patrol_route = plan_patrol(graph, stations[0])
        return MissionManager(graph, patrol_route, stations, config_path=self.drone_config_path)

    def _reset_world_features(self):
        """Extension point for curriculum-specific scene geometry."""

    def _advance_world_features(self):
        """Extension point for moving obstacles before each physics step."""

    def _observe(self, readings=None):
        return self.observations.observe(self.drone, self.lidar, self.mission, lidar_distances=readings)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        options = {} if options is None else options
        city_seed = options.get("city_seed", seed)
        if city_seed is None:
            city_seed = int(self.np_random.integers(0, 2**32))
        self.city_seed = int(city_seed)

        self.city = self._create_city()
        self.mission = self._create_mission()
        self.rewards.reset()
        self.episode_steps = 0
        self.physics_steps = 0

        try:
            mode = "GUI" if self.render_mode == "human" else "DIRECT"
            self.simulation = CitySimulation(self.city, mode=mode)
            client = self.simulation.client_id
            p.setTimeStep(self.physics_timestep, physicsClientId=client)
            p.setRealTimeSimulation(0, physicsClientId=client)
            self.drone = Drone(client, self.mission.start_position, config_path=self.drone_config_path)
            self.lidar = Lidar3D(self.drone)
            self._reset_world_features()
            if self.render_mode == "human":
                p.resetDebugVisualizerCamera(
                    self.lidar.max_range * 1.5, 35, -50, self.mission.start_position, physicsClientId=client,
                )
            observation = self._observe()
        except BaseException:
            self.close()
            raise

        self._needs_reset = False
        return observation, self._info()

    def _out_of_bounds(self, position):
        x, y, z = position
        size = self.city["size"]
        return not (0 <= x <= size and 0 <= y <= size and self.min_altitude <= z <= self.max_altitude)

    def _patrol_waypoint_id(self):
        return (self.mission.completed_patrols, self.mission.patrol_edge_index, self.mission.patrol_waypoint_index)

    def _terminal_reason(self, collision, boundary):
        if collision:
            return "collision"
        if boundary:
            return "boundary"
        if self.mission.battery.remaining_energy <= 0 and self.mission.state != MissionState.CHARGING:
            return "energy_depleted"
        if self.mission.completed_patrols >= self.patrol_cycles:
            return "patrol_completed"
        if self.mission.state == MissionState.EMERGENCY:
            return "mission_emergency"
        return None

    def _info(self, reason=None, components=None):
        return {
            "city_seed": self.city_seed,
            "mission_state": self.mission.state.value,
            "coverage": self.mission.coverage,
            "completed_patrols": self.mission.completed_patrols,
            "remaining_energy_wh": self.mission.battery.remaining_energy,
            "remaining_range_m": self.mission.battery.remaining_range,
            "episode_steps": self.episode_steps,
            "elapsed_seconds": self.physics_steps * self.physics_timestep,
            "end_reason": reason,
            "emergency_reason": self.mission.emergency_reason,
            "is_success": reason == "patrol_completed",
            "reward_components": {} if components is None else components,
        }

    def step(self, action):
        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset() before stepping the environment.")
        action = np.asarray(action, dtype=float)
        if action.shape != (4,) or not np.all(np.isfinite(action)):
            raise ValueError("Action must contain four finite values.")
        command = np.clip(action, -1, 1) * self.action_limits

        client = self.simulation.client_id
        components = {}
        reason = None
        readings = None
        self.episode_steps += 1

        for index in range(self.physics_steps_per_action):
            previous_position = self.mission.position
            previous_target = self.mission.target
            previous_state = self.mission.state
            previous_waypoint = self._patrol_waypoint_id()
            energy_before = self.mission.battery.remaining_energy

            # A docked drone is held stationary while the battery charges.
            if previous_state == MissionState.CHARGING:
                self.drone.apply_velocity_control(0, 0, 0, 0)
            else:
                self.drone.apply_velocity_control(*command)
            self._advance_world_features()
            p.stepSimulation(physicsClientId=client)
            self.physics_steps += 1

            position, _ = p.getBasePositionAndOrientation(self.drone.body_id, physicsClientId=client)
            collision = bool(p.getContactPoints(bodyA=self.drone.body_id, physicsClientId=client))
            boundary = self._out_of_bounds(position)
            self.mission.update(position, self.physics_timestep)
            if previous_state != MissionState.CHARGING and self.mission.state == MissionState.CHARGING:
                # Ideal docking arrests velocity at the confirmed arrival point.
                p.resetBaseVelocity(self.drone.body_id, (0, 0, 0), (0, 0, 0), physicsClientId=client)

            reached_waypoint = None
            if previous_state == MissionState.PATROL and previous_waypoint != self._patrol_waypoint_id():
                reached_waypoint = previous_waypoint

            reason = self._terminal_reason(collision, boundary)
            last_substep = index == self.physics_steps_per_action - 1 or reason is not None
            nearest_obstacle = float("inf")
            if last_substep:
                readings = self.lidar.scan()
                nearest_obstacle = float(readings.min())

            # Progress always uses the target active before this particular motion.
            # Time, motion energy and progress are accumulated over the physics steps.
            # Evaluate the proximity penalty once per agent action.
            _, step_components = self.rewards.compute(
                previous_position=previous_position, current_position=position, waypoint=previous_target,
                completed_patrols=self.mission.completed_patrols, reached_waypoint_id=reached_waypoint,
                collision=collision, nearest_obstacle_m=nearest_obstacle, boundary_violation=boundary,
                elapsed_seconds=self.physics_timestep,
                energy_consumed_wh=energy_before - self.mission.battery.remaining_energy,
            )
            for name, value in step_components.items():
                components[name] = components.get(name, 0.0) + value
            if reason is not None:
                break

        terminated = reason is not None
        truncated = not terminated and self.episode_steps >= self.max_episode_steps
        if truncated:
            reason = "time_limit"
        self._needs_reset = terminated or truncated
        observation = self._observe(readings)
        return observation, float(fsum(components.values())), terminated, truncated, self._info(reason, components)

    def render(self):
        if self.render_mode is None or self.render_mode == "human":
            return None
        if self.simulation is None:
            raise gym.error.ResetNeeded("Call reset() before rendering.")

        client = self.simulation.client_id
        position, _ = p.getBasePositionAndOrientation(self.drone.body_id, physicsClientId=client)
        width, height = 640, 480
        view = p.computeViewMatrixFromYawPitchRoll(position, 40, 35, -50, 0, 2)
        projection = p.computeProjectionMatrixFOV(60, width / height, 0.1, max(100, self.city["size"] * 3))
        _, _, rgba, _, _ = p.getCameraImage(
            width, height, view, projection, renderer=p.ER_TINY_RENDERER, physicsClientId=client,
        )
        return np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[:, :, :3].copy()

    def close(self):
        if self.simulation is not None:
            self.simulation.close()
            self.simulation = None
        self.drone = None
        self.lidar = None
        self.mission = None
        self._needs_reset = True
