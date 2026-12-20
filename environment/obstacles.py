from dataclasses import dataclass
from math import ceil, hypot, sin, sqrt, tau

import numpy as np
import pybullet as p


@dataclass(frozen=True)
class MovingObstacle:
    body_id: int
    centre: tuple
    direction: tuple
    amplitude: float
    period_s: float
    phase: float
    trajectory: str = "crossing"
    secondary: tuple | None = None

    def position(self, time_s):
        angle = tau * time_s / self.period_s + self.phase
        point = np.asarray(self.centre) + self.amplitude * sin(angle) * np.asarray(self.direction)
        if self.secondary is not None:
            # A smooth figure eight changes both heading and speed.
            point += 0.5 * self.amplitude * sin(2 * angle) * np.asarray(self.secondary)
        return point


class ObstacleField:
    """Static street posts and kinematic obstacles crossing the street."""

    TRAJECTORIES = {"crossing", "parallel", "head_on", "diagonal", "vertical", "weave"}

    def __init__(self, client_id):
        self.client_id = client_id
        self.static_ids = []
        self.moving = []

    def populate(self, graph, altitude, waypoint_spacing, static_count, dynamic_count, settings, rng,
                 *, variation=None, first_offset=None, clearance=0.0, trajectories=(), reference_speed=None):
        edges = list(graph.edges(data=True))
        count = static_count + dynamic_count
        if count > len(edges):
            raise ValueError("Configure at most one additional obstacle per street segment.")
        if not count:
            return

        period = settings["period_s"]
        selected = rng.choice(len(edges), count, replace=False)
        for index, selected_edge in enumerate(selected):
            start, end, data = edges[int(selected_edge)]
            dx, dy = end[0] - start[0], end[1] - start[1]
            length = hypot(dx, dy)
            sections = max(1, ceil(length / waypoint_spacing))
            radius = settings["radius_m"]
            # Place the obstacle between consecutive patrol waypoints.
            fraction = (sections // 2 + 0.5) / sections
            if length / sections <= 2 * radius:
                raise ValueError("Street waypoint spacing is too small for the configured obstacle.")
            lateral = 0.0
            height_above = radius
            if variation:
                radius = float(rng.uniform(*variation["radius_m"]))
                height_above = float(rng.uniform(*variation["height_above_route_m"]))
                spacing = length / sections
                margin = radius + clearance
                # Reserve both intersection approaches and every waypoint arrival zone.
                if sections < 3 or 2 * margin >= spacing or data["width"] / 2 <= margin:
                    raise ValueError("Obstacle cannot fit safely between waypoints on this street.")
                segment = int(rng.integers(1, sections - 1))
                # Centre longitudinal motion between waypoints to protect both arrival zones.
                if trajectories and index >= static_count:
                    along = (segment + 0.5) * spacing
                else:
                    along = segment * spacing + rng.uniform(margin, spacing - margin)
                fraction = along / length
                limit = min(variation["max_lateral_m"], data["width"] / 2 - margin)
                offset = first_offset if index == 0 and first_offset is not None else rng.uniform(-1, 1)
                lateral = limit * offset
            x = start[0] + fraction * dx - lateral * dy / length
            y = start[1] + fraction * dy + lateral * dx / length

            if index < static_count:
                half_height = (altitude + height_above) / 2
                body = self._add_box((x, y, half_height), (radius, radius, half_height), (0.83, 0.30, 0.12, 1))
                self.static_ids.append(body)
            else:
                centre = (x, y, altitude)
                body = self._add_box(centre, (radius, radius, radius), (0.92, 0.68, 0.13, 1))
                amplitude = min(settings["amplitude_m"], max(0.0, data["width"] / 2 - radius - abs(lateral)))
                # A shorter crossing period produces a faster obstacle.
                scale = rng.uniform(*variation["period_scale"]) if variation and "period_scale" in variation else 1.0
                period_s = period * scale
                forward = np.array([dx / length, dy / length, 0.0])
                across = np.array([-dy / length, dx / length, 0.0])
                direction, secondary = across, None
                phase = float(rng.uniform(0, tau))
                kind = str(rng.choice(trajectories)) if trajectories else "crossing"
                if kind in ("parallel", "head_on", "diagonal", "weave"):
                    amplitude = min(amplitude, spacing / 2 - margin)
                if kind in ("parallel", "head_on"):
                    # On the first outbound leg, meet the nominal flight at mid-swing.
                    # A different approach speed still changes the actual encounter.
                    direction = forward if kind == "parallel" else -forward
                    phase = -tau * along / (reference_speed * period_s)
                elif kind == "diagonal":
                    direction = (forward + rng.choice([-1, 1]) * across) / sqrt(2)
                elif kind == "vertical":
                    direction = (0, 0, 1)
                    amplitude = min(settings["amplitude_m"], altitude - radius)
                elif kind == "weave":
                    direction, secondary = across, tuple(forward)
                self.moving.append(MovingObstacle(
                    body, centre, tuple(direction), amplitude, period_s, phase, kind, secondary,
                ))
        self.update(0.0)

    def _add_box(self, position, half_extents, color):
        client = self.client_id
        collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents, physicsClientId=client)
        visual = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color, physicsClientId=client)
        return p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=collision, baseVisualShapeIndex=visual,
            basePosition=position, physicsClientId=client,
        )

    def update(self, elapsed_seconds):
        for obstacle in self.moving:
            position = obstacle.position(elapsed_seconds)
            p.resetBasePositionAndOrientation(
                obstacle.body_id, position, (0, 0, 0, 1), physicsClientId=self.client_id,
            )
