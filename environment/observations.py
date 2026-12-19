from math import cos, isfinite, pi, sin
from pathlib import Path

import numpy as np
import yaml


OBSERVATION_SIZE = 110
LIDAR_SIZE = 98
UNREACHABLE_STATION = -1.0
ROOT = Path(__file__).resolve().parents[1]


def _vector(values, size, name):
    vector = np.asarray(values, dtype=float)
    if vector.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},).")
    return vector


def _finite_vector(values, size, name):
    vector = _vector(values, size, name)
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values.")
    return vector


def heading_rotation(yaw):
    """Rotate heading-aligned vectors into world coordinates (roll/pitch ignored)."""
    c, s = cos(yaw), sin(yaw)
    return np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))


class ObservationBuilder:
    """Build a fixed-order float32 vector whose components are bounded by [-1, 1]."""

    def __init__(self, city_size, altitude_scale, velocity_scale, lidar_max_range, full_battery_range,
                 waypoint_scale=None, local_frame=False):
        self._position_scale = np.array((city_size, city_size, altitude_scale), dtype=float)
        self._waypoint_scale = self._position_scale if waypoint_scale is None else np.full(3, waypoint_scale, dtype=float)
        self.local_frame = local_frame
        self._velocity_scale = _finite_vector(velocity_scale, 3, "Velocity scale")
        self._lidar_max_range = float(lidar_max_range)
        self._full_battery_range = float(full_battery_range)
        scales = (*self._position_scale, *self._waypoint_scale, *self._velocity_scale, self._lidar_max_range, self._full_battery_range)
        if any(not isfinite(scale) or scale <= 0 for scale in scales):
            raise ValueError("Observation scales must be finite and positive.")

    @classmethod
    def from_config(cls, city_config_path=None, drone_config_path=None):
        city_path = ROOT / "configs" / "city.yaml" if city_config_path is None else city_config_path
        drone_path = ROOT / "configs" / "drone.yaml" if drone_config_path is None else drone_config_path
        with open(city_path, encoding="utf-8") as file:
            city = yaml.safe_load(file)
        with open(drone_path, encoding="utf-8") as file:
            drone = yaml.safe_load(file)

        settings = drone["observations"]
        battery = drone["battery"]
        return cls(
            city_size=city["world"]["size"],
            altitude_scale=settings["altitude_scale_m"],
            velocity_scale=settings["velocity_scale_m_s"],
            lidar_max_range=drone["lidar"]["max_range"],
            full_battery_range=battery["capacity_wh"] / battery["energy_per_meter"],
            waypoint_scale=settings.get("waypoint_scale_m"),
            local_frame=settings.get("local_frame", False),
        )

    def build(self, position, velocity, yaw, waypoint, lidar_distances, remaining_range_m, station_distance_m):
        """Normalize position, velocity, target offset and raw metric distances.

        A missing target gives a zero offset. An inaccessible station uses -1,
        distinct from reachable distances normalized to [0, 1].
        """
        position = _finite_vector(position, 3, "Position")
        velocity = _finite_vector(velocity, 3, "Velocity")
        if not isfinite(yaw) or not isfinite(remaining_range_m):
            raise ValueError("Yaw and remaining battery range must be finite.")

        relative = np.zeros(3) if waypoint is None else _finite_vector(waypoint, 3, "Waypoint") - position
        if self.local_frame:
            world_to_heading = heading_rotation(yaw).T
            velocity = world_to_heading @ velocity
            relative = world_to_heading @ relative
        lidar = _vector(lidar_distances, LIDAR_SIZE, "LiDAR")
        # Positive infinity represents no return. Invalid readings are treated conservatively.
        lidar = np.nan_to_num(lidar, nan=0.0, posinf=self._lidar_max_range, neginf=0.0)

        yaw = (yaw + pi) % (2 * pi) - pi
        if station_distance_m is None or not isfinite(station_distance_m) or station_distance_m < 0:
            station = UNREACHABLE_STATION
        else:
            station = np.clip(station_distance_m / self._full_battery_range, 0, 1)

        observation = np.concatenate((
            np.clip(position / self._position_scale, 0, 1),           # 0:3
            np.clip(velocity / self._velocity_scale, -1, 1),          # 3:6
            (yaw / pi,),                                             # 6
            np.clip(relative / self._waypoint_scale, -1, 1),         # 7:10
            np.clip(lidar / self._lidar_max_range, 0, 1),             # 10:108
            (np.clip(remaining_range_m / self._full_battery_range, 0, 1), station),  # 108:110
        )).astype(np.float32)
        if observation.shape != (OBSERVATION_SIZE,) or not np.all(np.isfinite(observation)):
            raise ValueError("Observation must contain exactly 110 finite values.")
        return observation

    def observe(self, drone, lidar, mission, lidar_distances=None):
        """Read the current observation from the existing PyBullet and mission modules."""
        import pybullet as p
        from mission.mission_manager import MissionState

        position, orientation = p.getBasePositionAndOrientation(drone.body_id, physicsClientId=drone.client_id)
        velocity, _ = p.getBaseVelocity(drone.body_id, physicsClientId=drone.client_id)
        yaw = p.getEulerFromQuaternion(orientation)[2]
        street = mission.current_street if mission.state == MissionState.PATROL else None
        return_plan = mission.safety.plan_return(position, street)
        return self.build(
            position, velocity, yaw, mission.target, lidar.scan() if lidar_distances is None else lidar_distances,
            mission.battery.remaining_range, return_plan.distance_m if return_plan is not None else None,
        )
