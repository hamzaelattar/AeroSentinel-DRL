from math import cos, isfinite, radians, sin, tau

import numpy as np
import pybullet as p


def _level_rays():
    directions = []
    for elevation, count in ((0, 32), (30, 16), (60, 16), (-30, 16), (-60, 16)):
        angle = radians(elevation)
        for index in range(count):
            azimuth = tau * index / count
            directions.append((cos(angle) * cos(azimuth), cos(angle) * sin(azimuth), sin(angle)))
    directions.extend(((0, 0, 1), (0, 0, -1)))
    return np.asarray(directions)


class Lidar3D:
    """A 98-ray scan in a level frame that follows the drone's heading."""

    def __init__(self, drone, max_range=None):
        self.drone = drone
        self.max_range = drone.config["lidar"]["max_range"] if max_range is None else max_range
        if not isfinite(self.max_range) or self.max_range <= 0:
            raise ValueError("LiDAR range must be finite and positive.")

        self._directions = _level_rays()
        self._line_ids = [-1] * len(self._directions)

    def rays(self):
        """Return the sensor centre and 98 world-space unit vectors in scan order."""
        position, orientation = p.getBasePositionAndOrientation(
            self.drone.body_id, physicsClientId=self.drone.client_id,
        )
        _, _, yaw = p.getEulerFromQuaternion(orientation)
        heading = np.array(((cos(yaw), -sin(yaw), 0), (sin(yaw), cos(yaw), 0), (0, 0, 1)))
        return np.asarray(position), self._directions @ heading.T

    def scan(self, draw=False):
        """Return 98 float32 distances in metres. Optionally draw them in GUI mode."""
        centre, directions = self.rays()
        start = centre.tolist()
        ends = centre + self.max_range * directions
        client = self.drone.client_id
        hits = p.rayTestBatch(
            [start] * len(directions), ends.tolist(), collisionFilterMask=~self.drone.COLLISION_GROUP,
            physicsClientId=client,
        )
        distances = np.asarray([self.max_range * (hit[2] if hit[0] >= 0 else 1.0) for hit in hits],
                               dtype=np.float32)

        if draw:
            for index, (end, hit) in enumerate(zip(ends, hits)):
                if hit[0] >= 0:
                    end, color = hit[3], (1.0, 0.30, 0.13)
                else:
                    color = (0.15, 0.75, 0.95)
                self._line_ids[index] = p.addUserDebugLine(
                    start, end, lineColorRGB=color, lineWidth=1.5,
                    replaceItemUniqueId=self._line_ids[index], physicsClientId=client,
                )

        return distances


def main():
    """Display a scan from a street intersection in the generated city."""
    from time import sleep

    from environment.city_generator import generate_city
    from environment.drone import Drone
    from environment.simulation import CitySimulation

    city = generate_city()
    with CitySimulation(city, mode="GUI") as simulation:
        client = simulation.client_id
        mid = city["size"] / 2
        x, y = min(city["graph"], key=lambda node: (node[0] - mid) ** 2 + (node[1] - mid) ** 2)
        position = (x, y, 5)
        drone = Drone(client, position)
        lidar = Lidar3D(drone)
        p.resetDebugVisualizerCamera(2.5 * lidar.max_range, 35, -55, position, physicsClientId=client)
        distances = lidar.scan(draw=True)
        print(f"LiDAR: {len(distances)} rays. Downward distance: {distances[-1]:.2f} m.", flush=True)
        try:
            while p.isConnected(physicsClientId=client):
                sleep(0.05)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
