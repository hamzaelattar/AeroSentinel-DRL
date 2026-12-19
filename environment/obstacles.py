from dataclasses import dataclass
from math import ceil, hypot, sin, tau

import numpy as np
import pybullet as p


@dataclass(frozen=True)
class MovingObstacle:
    body_id: int
    centre: tuple
    lateral_direction: tuple
    amplitude: float
    period_s: float
    phase: float


class ObstacleField:
    """Static street posts and kinematic obstacles crossing the street."""

    def __init__(self, client_id):
        self.client_id = client_id
        self.static_ids = []
        self.moving = []

    def populate(self, graph, altitude, waypoint_spacing, static_count, dynamic_count, settings, rng):
        edges = list(graph.edges(data=True))
        count = static_count + dynamic_count
        if count > len(edges):
            raise ValueError("Configure at most one additional obstacle per street segment.")
        if not count:
            return

        radius = settings["radius_m"]
        period = settings["period_s"]
        selected = rng.choice(len(edges), count, replace=False)
        for index, selected_edge in enumerate(selected):
            start, end, data = edges[int(selected_edge)]
            dx, dy = end[0] - start[0], end[1] - start[1]
            length = hypot(dx, dy)
            sections = max(1, ceil(length / waypoint_spacing))
            # Place the obstacle between consecutive patrol waypoints.
            fraction = (sections // 2 + 0.5) / sections
            if length / sections <= 2 * radius:
                raise ValueError("Street waypoint spacing is too small for the configured obstacle.")
            x, y = start[0] + fraction * dx, start[1] + fraction * dy

            if index < static_count:
                half_height = (altitude + radius) / 2
                body = self._add_box((x, y, half_height), (radius, radius, half_height), (0.83, 0.30, 0.12, 1))
                self.static_ids.append(body)
            else:
                centre = (x, y, altitude)
                body = self._add_box(centre, (radius, radius, radius), (0.92, 0.68, 0.13, 1))
                amplitude = min(settings["amplitude_m"], max(0.0, data["width"] / 2 - radius))
                self.moving.append(MovingObstacle(
                    body, centre, (-dy / length, dx / length, 0), amplitude, period, float(rng.uniform(0, tau)),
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
            displacement = obstacle.amplitude * sin(tau * elapsed_seconds / obstacle.period_s + obstacle.phase)
            position = np.asarray(obstacle.centre) + displacement * np.asarray(obstacle.lateral_direction)
            p.resetBasePositionAndOrientation(
                obstacle.body_id, position, (0, 0, 0, 1), physicsClientId=self.client_id,
            )
