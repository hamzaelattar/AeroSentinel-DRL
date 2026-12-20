from math import atan2, dist, fsum, isfinite, pi
from pathlib import Path

import gymnasium as gym
import numpy as np
import pybullet as p
import yaml

from environment.avoidance import DirectionalAvoidance
from environment.city_generator import generate_city
from environment.drone import Drone
from environment.lidar_motion import LidarMotion
from environment.observations import OBSERVATION_SIZE, ObservationBuilder, heading_rotation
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

        self.navigation = flight.get("navigation", "direct")
        self.avoidance = DirectionalAvoidance(
            flight.get("obstacle_avoidance", {}), config["drone"]["radius"], float(velocity_limits.max()),
        )
        if self.navigation not in ("direct", "residual"):
            raise ValueError("Navigation must be direct or residual.")
        self.reference_gain = float(flight.get("reference_gain", 1.5))
        self.reference_speed = float(flight.get("reference_speed_m_s", 2.2))
        self.residual_limits = np.asarray(flight.get("residual_limits", self.action_limits), dtype=float)
        if (self.residual_limits.shape != (4,) or not np.all(np.isfinite(self.residual_limits))
                or np.any(self.residual_limits <= 0) or not isfinite(self.reference_gain)
                or self.reference_gain <= 0 or not isfinite(self.reference_speed) or self.reference_speed <= 0):
            raise ValueError("Reference and residual limits must be finite and positive.")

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
        self.stall_timeout = float(settings.get("stall_timeout_s", 0))
        self.stall_progress = float(settings.get("stall_progress_m", 0.5))
        if not isfinite(self.stall_timeout) or self.stall_timeout < 0 or not isfinite(self.stall_progress) or self.stall_progress <= 0:
            raise ValueError("Stall settings must be finite, with positive progress threshold.")
        if not isfinite(self.physics_timestep) or self.physics_timestep <= 0:
            raise ValueError("The physics timestep must be finite and positive.")
        for value in (self.physics_steps_per_action, self.max_episode_steps, self.patrol_cycles):
            if type(value) is not int or value <= 0:
                raise ValueError("Physics steps, episode steps and patrol cycles must be positive integers.")

        self.station_indices = settings["station_indices"]
        if not self.station_indices:
            raise ValueError("Configure at least one charging station.")
        self.metadata = {**self.metadata, "render_fps": max(1, round(1 / (self.physics_timestep * self.physics_steps_per_action)))}

        motion = config["observations"].get("motion")
        self.motion = LidarMotion(**motion) if motion else None
        size = OBSERVATION_SIZE + (self.motion.size if self.motion else 0)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(size,), dtype=np.float32)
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

    def _initial_yaw(self):
        return 0.0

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
        observation = self.observations.observe(self.drone, self.lidar, self.mission, lidar_distances=readings)
        guard_enabled = self.navigation == "residual" and self.avoidance.enabled
        if guard_enabled or self.motion:
            position, directions = self.lidar.rays()
            timestamp = self.physics_steps * self.physics_timestep
            # The policy, motion estimator and safety monitor share the same noisy scan.
            ranges = observation[10:108] * self.lidar.max_range
            if guard_enabled:
                self.avoidance.record(timestamp, directions, ranges, self.lidar.max_range)
            if self.motion:
                features = self.motion.update(timestamp, position, directions, ranges, self.lidar.max_range)
                observation = np.concatenate((observation, features))
        return observation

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
        self.total_reward_components = {}
        self.recharge_count = 0
        self._stall_key = None
        self._stall_best_distance = float("inf")
        self._stall_last_progress = 0.0
        self.last_command = np.zeros(4)
        self.last_requested_command = np.zeros(4)
        self.avoidance.reset()
        if self.motion:
            self.motion.reset()
        self.safety_interventions = 0
        self.risky_commands = 0
        self.last_safety_risk = 0.0
        self.minimum_ttc_s = None
        self.collision_type = None
        self.collision_speed_m_s = None

        try:
            mode = "GUI" if self.render_mode == "human" else "DIRECT"
            self.simulation = CitySimulation(self.city, mode=mode)
            client = self.simulation.client_id
            p.setTimeStep(self.physics_timestep, physicsClientId=client)
            p.setRealTimeSimulation(0, physicsClientId=client)
            self.drone = Drone(client, self.mission.start_position, yaw=self._initial_yaw(),
                               config_path=self.drone_config_path)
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

    def _command(self, action):
        action = np.clip(action, -1, 1)
        if self.mission.state == MissionState.CHARGING:
            return np.zeros(4)
        if self.navigation == "direct":
            return action * self.action_limits
        position, orientation = p.getBasePositionAndOrientation(
            self.drone.body_id, physicsClientId=self.drone.client_id)
        yaw = p.getEulerFromQuaternion(orientation)[2]
        rotation = heading_rotation(yaw)
        target = self.mission.target
        offset = np.zeros(3) if target is None else np.asarray(target) - position
        reference = self.reference_gain * offset
        if self.mission.policy_altitude and self.mission.state == MissionState.PATROL:
            reference[2] = 0.0  # The policy alone commands vertical speed during patrol.
        horizontal_speed = np.linalg.norm(reference[:2])
        if horizontal_speed > self.reference_speed:
            reference[:2] *= self.reference_speed / horizontal_speed
        if self.avoidance.active:
            # Slow the attraction toward a blocked waypoint before adding the
            # policy correction, so braking does not suppress evasive actions.
            velocity, _ = p.getBaseVelocity(self.drone.body_id, physicsClientId=self.drone.client_id)
            reference, _, _ = self.avoidance.limit(reference, velocity)
        heading_error = 0.0
        if np.linalg.norm(offset[:2]) > self.mission.arrival_tolerance:
            heading_error = (atan2(offset[1], offset[0]) - yaw + pi) % (2 * pi) - pi
        reference_yaw = np.clip(heading_error, -self.action_limits[3], self.action_limits[3])
        # The policy uses the same heading-aligned axes as the LiDAR.
        correction = action * self.residual_limits
        command = np.append(reference + rotation @ correction[:3], reference_yaw + correction[3])
        command = np.clip(command, -self.action_limits, self.action_limits)
        horizontal_speed = np.linalg.norm(command[:2])
        if horizontal_speed > self.action_limits[0]:
            command[:2] *= self.action_limits[0] / horizontal_speed
        return command

    def _stalled(self):
        target = self.mission.target
        now = self.physics_steps * self.physics_timestep
        if not self.stall_timeout or target is None or self.mission.state == MissionState.CHARGING:
            self._stall_key = None
            return False
        key = (self.mission.state, tuple(target))
        distance = (self.mission.patrol_distance() if self.mission.state == MissionState.PATROL
                    else dist(self.mission.position, target))
        if key != self._stall_key or distance <= self._stall_best_distance - self.stall_progress:
            self._stall_key = key
            self._stall_best_distance = distance
            self._stall_last_progress = now
        return now - self._stall_last_progress >= self.stall_timeout

    def _collision_kind(self, contacts):
        bodies = {contact[2] for contact in contacts}
        if bodies.intersection(self.simulation.building_ids):
            return "building"
        if self.simulation.ground_id in bodies:
            return "ground"
        return "other"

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
            "waypoints_reached": self.rewards.rewarded_waypoints,
            "recharges": self.recharge_count,
            "collision_type": self.collision_type,
            "collision_speed_m_s": self.collision_speed_m_s,
            "safety_interventions": self.safety_interventions,
            "safety_risk": self.last_safety_risk,
            "risky_commands": self.risky_commands,
            "minimum_ttc_s": self.minimum_ttc_s,
            "episode_reward_components": dict(self.total_reward_components),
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
        command = self._command(action)
        self.last_requested_command = command.copy()
        velocity, _ = p.getBaseVelocity(self.drone.body_id, physicsClientId=self.drone.client_id)
        self.last_safety_risk = 0.0
        if self.navigation == "residual" and self.mission.state != MissionState.CHARGING:
            command[:3], self.last_safety_risk, ttc = self.avoidance.limit(command[:3], velocity)
            if self.last_safety_risk > 0:
                self.risky_commands += 1
                if self.avoidance.active:
                    self.safety_interventions += 1
            if ttc is not None and (self.minimum_ttc_s is None or ttc < self.minimum_ttc_s):
                self.minimum_ttc_s = ttc
        self.last_command = command.copy()
        # Penalize abrupt commands relative to measured motion, which is part of the observation.
        tracking_error = float(np.mean(((command[:3] - velocity) / self.action_limits[:3]) ** 2))
        if self.mission.state == MissionState.CHARGING:
            tracking_error = 0.0
        risk_reward = self.avoidance.active or self.rewards.coefficients.penalize_monitored_risk
        start_physics_steps = self.physics_steps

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
            contacts = p.getContactPoints(bodyA=self.drone.body_id, physicsClientId=client)
            collision = bool(contacts)
            if collision:
                self.collision_type = self._collision_kind(contacts)
                # Approach speed measured at the beginning of the failing control interval.
                self.collision_speed_m_s = float(np.linalg.norm(velocity))
            boundary = self._out_of_bounds(position)
            self.mission.update(position, self.physics_timestep)
            if previous_state != MissionState.CHARGING and self.mission.state == MissionState.CHARGING:
                self.recharge_count += 1
                # Ideal docking arrests velocity at the confirmed arrival point.
                p.resetBaseVelocity(self.drone.body_id, (0, 0, 0), (0, 0, 0), physicsClientId=client)

            reached_waypoint = None
            if previous_state == MissionState.PATROL and previous_waypoint != self._patrol_waypoint_id():
                reached_waypoint = previous_waypoint

            reason = self._terminal_reason(collision, boundary)
            stalled = reason is None and self._stalled()
            if stalled:
                reason = "stalled"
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
                proximity_seconds=(self.physics_steps - start_physics_steps) * self.physics_timestep if last_substep else 0.0,
                tracking_error=tracking_error if last_substep else 0.0, stalled=stalled,
                # Optional training signal only. Monitor mode never overrides flight commands.
                dangerous_speed=self.last_safety_risk if last_substep and risk_reward else 0.0,
                energy_consumed_wh=energy_before - self.mission.battery.remaining_energy,
            )
            for name, value in step_components.items():
                components[name] = components.get(name, 0.0) + value
            if reason is not None:
                break

        for name, value in components.items():
            self.total_reward_components[name] = self.total_reward_components.get(name, 0.0) + value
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
