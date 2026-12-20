from dataclasses import dataclass, fields
from math import dist, fsum, isfinite, isnan
from numbers import Integral
from pathlib import Path

import yaml


@dataclass(frozen=True)
class RewardCoefficients:
    progress: float
    waypoint: float
    patrol: float
    collision: float
    proximity: float
    boundary: float
    time: float
    energy: float
    proximity_threshold_m: float
    smoothness: float = 0.0
    stall: float = 0.0
    proximity_per_second: bool = False
    dangerous_speed: float = 0.0
    penalize_monitored_risk: bool = False
    altitude: float = 0.0
    altitude_tolerance_m: float = 0.0
    scale: float = 1.0

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{field.name} must be finite and nonnegative.")
        if self.scale <= 0:
            raise ValueError("Reward scale must be positive.")
        if self.proximity_threshold_m <= 0:
            raise ValueError("Proximity threshold must be positive.")


def _point(values, name):
    point = tuple(values)
    if len(point) != 3 or not all(isfinite(value) for value in point):
        raise ValueError(f"{name} must contain three finite coordinates.")
    return point


class RewardCalculator:
    """Compute step rewards using one immutable set of coefficients per experiment."""

    def __init__(self, config_path=None):
        if config_path is None:
            config_path = Path(__file__).resolve().parents[1] / "configs" / "rewards.yaml"
        with open(config_path, encoding="utf-8") as file:
            self._coefficients = RewardCoefficients(**yaml.safe_load(file))
        self.reset()

    @property
    def coefficients(self):
        return self._coefficients

    @property
    def rewarded_waypoints(self):
        return len(self._rewarded_waypoints)

    def reset(self):
        """Clear episode progress while keeping the experiment coefficients."""
        self._rewarded_waypoints = set()
        self._completed_patrols = 0

    def compute(
        self, *, previous_position, current_position, waypoint, completed_patrols,
        reached_waypoint_id=None, collision=False, nearest_obstacle_m=float("inf"),
        boundary_violation=False, elapsed_seconds=1.0, energy_consumed_wh=0.0,
        proximity_seconds=None, tracking_error=0.0, stalled=False, dangerous_speed=0.0,
    ):
        """Return (total reward, weighted components).

        Measure progress towards the target active before the movement. A reached
        waypoint has a stable occurrence ID, for example (cycle, street index,
        waypoint index) captured before advancing the patrol. Pass None if no
        waypoint was confirmed. completed_patrols is the cumulative episode count.

        Time is measured in seconds and energy in Wh. The closest obstacle
        distance is the minimum raw LiDAR distance in metres.
        """
        previous = _point(previous_position, "Previous position")
        current = _point(current_position, "Current position")
        if not isinstance(completed_patrols, Integral) or completed_patrols < self._completed_patrols:
            raise ValueError("Completed patrol count must be a nondecreasing integer.")
        if not isfinite(elapsed_seconds) or elapsed_seconds < 0 or not isfinite(energy_consumed_wh):
            raise ValueError("Elapsed time and energy must be finite, with nonnegative elapsed time.")

        if not isfinite(dangerous_speed) or not 0 <= dangerous_speed <= 1:
            raise ValueError("Unsafe speed request must be normalized to [0, 1].")
        if not isfinite(tracking_error) or tracking_error < 0:
            raise ValueError("Tracking error must be finite and nonnegative.")
        duration = elapsed_seconds if proximity_seconds is None else proximity_seconds
        if not isfinite(duration) or duration < 0:
            raise ValueError("Proximity duration must be finite and nonnegative.")

        weights = self.coefficients
        progress_m = 0.0
        if waypoint is not None:
            target = _point(waypoint, "Waypoint")
            progress_m = dist(previous, target) - dist(current, target)

        new_waypoint = reached_waypoint_id is not None and reached_waypoint_id not in self._rewarded_waypoints
        new_patrols = completed_patrols - self._completed_patrols

        nearest = float(nearest_obstacle_m)
        if isnan(nearest):
            nearest = 0.0
        nearest = max(0.0, nearest)
        proximity = max(0.0, 1.0 - nearest / weights.proximity_threshold_m)

        components = {
            "progress": weights.progress * progress_m,
            "waypoint": weights.waypoint if new_waypoint else 0.0,
            "patrol": weights.patrol * new_patrols,
            "collision": -weights.collision if collision else 0.0,
            "proximity": -weights.proximity * proximity * (duration if weights.proximity_per_second else 1),
            "boundary": -weights.boundary if boundary_violation else 0.0,
            "time": -weights.time * elapsed_seconds,
            "energy": -weights.energy * max(0.0, energy_consumed_wh),
        }
        if weights.smoothness:
            components["smoothness"] = -weights.smoothness * tracking_error
        if weights.stall:
            components["stall"] = -weights.stall if stalled else 0.0
        if weights.dangerous_speed:
            components["dangerous_speed"] = -weights.dangerous_speed * dangerous_speed * duration
        if weights.altitude:
            # No penalty inside the preferred corridor. Excursions remain possible.
            error = abs(current[2] - target[2]) if waypoint is not None else 0.0
            excess = max(0.0, error - weights.altitude_tolerance_m)
            components["altitude"] = -weights.altitude * excess ** 2 * elapsed_seconds
        if weights.scale != 1.0:
            components = {name: value * weights.scale for name, value in components.items()}
        total = fsum(components.values())
        if not isfinite(total):
            raise ValueError("Reward must be finite.")

        if new_waypoint:
            self._rewarded_waypoints.add(reached_waypoint_id)
        self._completed_patrols = completed_patrols
        return total, components
