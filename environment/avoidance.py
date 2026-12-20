from collections import deque
from math import isfinite

import numpy as np


class DirectionalAvoidance:
    """Estimate closing range from recent level LiDAR scans and limit unsafe motion.

    Scan directions are in world axes, so yaw changes do not rotate old rays into
    a different corridor. Range decreases include the drone's own motion.
    """

    def __init__(self, settings, drone_radius, max_speed):
        # Older checkpoints only specify "enabled".
        default = "active" if settings.get("enabled", False) else "disabled"
        self.set_mode(settings.get("mode", default))
        self.radius = drone_radius
        self.max_speed = max_speed
        self.margin = float(settings.get("margin_m", 0.25))
        self.lookahead = float(settings.get("lookahead_s", 0.85))
        self.angular_uncertainty = float(settings.get("angular_uncertainty", 0.09))
        self.closing_deadband = float(settings.get("closing_deadband_m_s", 0.3))
        self.max_obstacle_speed = float(settings.get("max_obstacle_speed_m_s", 2.5))
        history_size = settings.get("history_size", 4)
        values = (self.margin, self.lookahead, self.angular_uncertainty,
                  self.closing_deadband, self.max_obstacle_speed)
        if (any(not isfinite(value) or value < 0 for value in values)
                or self.lookahead <= 0 or type(history_size) is not int or history_size < 2):
            raise ValueError("Invalid directional avoidance settings.")
        self.history = deque(maxlen=history_size)

    def set_mode(self, mode):
        if mode not in ("disabled", "monitor", "active"):
            raise ValueError("Avoidance mode must be disabled, monitor or active.")
        self.mode = mode
        self.enabled = mode != "disabled"
        self.active = mode == "active"

    def reset(self):
        self.history.clear()

    def record(self, timestamp, directions, distances, max_range):
        if not self.enabled:
            return
        distances = np.asarray(distances, dtype=float)
        detected = np.isfinite(distances) & (distances >= 0) & (distances < max_range - 1e-3)
        ranges = distances[detected]
        points = np.asarray(directions)[detected] * np.maximum(ranges, 1e-3)[:, None]
        if self.history and timestamp <= self.history[-1][0]:
            self.history.pop()
        self.history.append((timestamp, points, ranges))

    def _corridor_distance(self, frame, direction):
        _, points, ranges = frame
        along = points @ direction
        lateral = np.linalg.norm(points - along[:, None] * direction, axis=1)
        # Account for the sphere radius, desired clearance and angular ray spacing.
        corridor = (along > 0) & (lateral < self.radius + self.margin + self.angular_uncertainty * ranges)
        return float(along[corridor].min()) if np.any(corridor) else float("inf")

    def limit(self, requested, actual_velocity):
        """Return the bounded velocity, normalized unsafe speed request, and TTC in seconds."""
        velocity = np.asarray(requested, dtype=float)
        speed = float(np.linalg.norm(velocity))
        if not self.enabled or not self.history or speed < 1e-3:
            return velocity, 0.0, None

        direction = velocity / speed
        latest = self.history[-1]
        distance = self._corridor_distance(latest, direction)
        if not isfinite(distance):
            return velocity, 0.0, None

        clearance = max(0.0, distance - self.radius - self.margin)
        own_speed = max(0.0, float(np.dot(actual_velocity, direction)))
        rates = []
        for frame in list(self.history)[:-1]:
            previous = self._corridor_distance(frame, direction)
            elapsed = latest[0] - frame[0]
            if isfinite(previous) and elapsed > 0:
                change = previous - distance
                # Ignore a jump between unrelated ray returns in different scans.
                if abs(change) <= (self.max_speed + self.max_obstacle_speed) * elapsed + 0.5:
                    rates.append(change / elapsed)

        closing_rate = max(0.0, float(np.median(rates))) if rates else own_speed
        # A range trend is not an obstacle identity. Bound the extra approach
        # speed to reduce sensitivity to noise and changing ray intersections.
        extra_closing = np.clip(closing_rate - own_speed - self.closing_deadband,
                                0.0, self.max_obstacle_speed)
        # The shortest safe speed in the requested swept corridor. Lateral or
        # vertical evasive requests have their own corridor and can stay fast.
        safe_speed = max(0.0, clearance / self.lookahead - extra_closing)
        risk = float(np.clip((speed - safe_speed) / self.max_speed, 0.0, 1.0))
        applied = velocity * min(1.0, safe_speed / speed)
        ttc = clearance / closing_rate if closing_rate > 1e-3 else None
        return (applied if self.active else velocity), risk, ttc
