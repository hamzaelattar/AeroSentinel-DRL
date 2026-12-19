import unittest
from math import cos, pi, radians, sin

import numpy as np
import pybullet as p

from environment.drone import Drone
from environment.sensors import Lidar3D


class LidarTests(unittest.TestCase):
    def setUp(self):
        self.client = p.connect(p.DIRECT)
        self.addCleanup(p.disconnect, physicsClientId=self.client)
        self.position = np.array((0.0, 0.0, 5.0))
        self.drone = Drone(self.client, self.position)
        self.lidar = Lidar3D(self.drone, max_range=12)

    def box(self, position, half_extents, euler=(0, 0, 0)):
        shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents, physicsClientId=self.client)
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape, basePosition=position,
                          baseOrientation=p.getQuaternionFromEuler(euler), physicsClientId=self.client)

    def test_ray_order_and_angles_and_clear_scene(self):
        _, rays = self.lidar.rays()
        self.assertEqual(rays.shape, (98, 3))
        np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1, atol=1e-12)
        for start, stop, angle in ((0, 32, 0), (32, 48, 30), (48, 64, 60),
                                   (64, 80, -30), (80, 96, -60)):
            azimuths = np.arange(stop - start) * (2 * pi / (stop - start))
            elevation = radians(angle)
            expected = np.column_stack((cos(elevation) * np.cos(azimuths),
                                        cos(elevation) * np.sin(azimuths),
                                        np.full(stop - start, sin(elevation))))
            np.testing.assert_allclose(rays[start:stop], expected, atol=1e-12)
        np.testing.assert_array_equal(rays[96:], ((0, 0, 1), (0, 0, -1)))

        distances = self.lidar.scan()
        self.assertEqual(distances.shape, (98,))
        self.assertEqual(distances.dtype, np.float32)
        np.testing.assert_array_equal(distances, 12)

    def test_known_obstacles_are_measured_from_the_drone_centre(self):
        known_distances = {0: 4, 32: 6, 48: 7, 64: 6, 80: 4.5, 96: 6, 97: 5}
        for index, angle in ((0, 0), (32, 30), (48, 60), (64, -30), (80, -60)):
            elevation = radians(angle)
            direction = np.array((cos(elevation), 0, sin(elevation)))
            centre = self.position + (known_distances[index] + 0.25) * direction
            self.box(centre, (0.25, 0.35, 0.35), euler=(0, -elevation, 0))
        self.box((0, 0, 11.25), (0.5, 0.5, 0.25))
        self.box((0, 0, -0.25), (15, 15, 0.25))

        distances = self.lidar.scan()
        for index, expected in known_distances.items():
            with self.subTest(ray=index):
                self.assertAlmostEqual(distances[index], expected, places=2)
        self.assertEqual(distances[16], 12)

    def test_heading_is_kept_while_roll_and_pitch_are_compensated(self):
        self.box((0, 5.25, 5), (0.8, 0.25, 1))
        self.box((0, 0, -0.25), (15, 15, 0.25))

        heading = pi / 2
        flat = p.getQuaternionFromEuler((0, 0, heading))
        p.resetBasePositionAndOrientation(self.drone.body_id, self.position, flat, physicsClientId=self.client)
        _, level_rays = self.lidar.rays()
        level_scan = self.lidar.scan()

        tilted = p.getQuaternionFromEuler((0.7, -0.65, heading))
        p.resetBasePositionAndOrientation(self.drone.body_id, self.position, tilted, physicsClientId=self.client)
        _, compensated = self.lidar.rays()
        np.testing.assert_allclose(compensated, level_rays, atol=1e-12)
        np.testing.assert_allclose(self.lidar.scan(), level_scan, atol=1e-5)
        np.testing.assert_allclose(compensated[0], (0, 1, 0), atol=1e-12)
        self.assertAlmostEqual(level_scan[0], 5, places=3)
        self.assertAlmostEqual(level_scan[-1], 5, places=3)

    def test_wall_in_contact_with_the_drone_remains_visible(self):
        radius = self.drone.radius
        self.box((radius + 0.25, 0, 5), (0.25, 1, 1))
        self.assertAlmostEqual(self.lidar.scan()[0], radius, places=5)
