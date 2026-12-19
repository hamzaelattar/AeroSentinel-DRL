import unittest

import numpy as np
import pybullet as p

from environment.drone import Drone


class DroneTests(unittest.TestCase):
    def setUp(self):
        self.client = p.connect(p.DIRECT)
        self.addCleanup(p.disconnect, physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        self.drone = Drone(self.client, (0, 0, 5), yaw=0.6)

    def test_velocity_and_yaw_rate_follow_continuous_world_commands(self):
        command = (1.2, -0.7, 0.9, 0.8)
        self.drone.apply_velocity_control(*command)
        linear, angular = p.getBaseVelocity(self.drone.body_id, physicsClientId=self.client)
        np.testing.assert_array_equal(linear, (0, 0, 0))
        np.testing.assert_array_equal(angular, (0, 0, 0))
        p.stepSimulation(physicsClientId=self.client)

        for _ in range(359):
            self.drone.apply_velocity_control(*command)
            p.stepSimulation(physicsClientId=self.client)

        linear, angular = p.getBaseVelocity(self.drone.body_id, physicsClientId=self.client)
        np.testing.assert_allclose(linear, command[:3], atol=0.01)
        np.testing.assert_allclose(angular, (0, 0, command[3]), atol=0.01)
        position, orientation = p.getBasePositionAndOrientation(self.drone.body_id, physicsClientId=self.client)
        self.assertGreater(position[0], 1)
        self.assertLess(position[1], -0.6)
        self.assertGreater(position[2], 6)
        self.assertGreater(p.getEulerFromQuaternion(orientation)[2], 1.5)

    def test_hover_compensates_gravity_and_recovers_from_tilt(self):
        tilt = p.getQuaternionFromEuler((0.35, -0.25, 0.6))
        p.resetBasePositionAndOrientation(self.drone.body_id, (0, 0, 5), tilt, physicsClientId=self.client)
        for _ in range(480):
            self.drone.apply_velocity_control(0, 0, 0, 0)
            p.stepSimulation(physicsClientId=self.client)

        position, orientation = p.getBasePositionAndOrientation(self.drone.body_id, physicsClientId=self.client)
        np.testing.assert_allclose(position, (0, 0, 5), atol=1e-6)
        np.testing.assert_allclose(p.getEulerFromQuaternion(orientation)[:2], (0, 0), atol=0.01)

    def test_velocity_controller_keeps_physical_wall_contacts(self):
        shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=(0.25, 2, 2), physicsClientId=self.client)
        wall = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape, basePosition=(1.25, 0, 5),
                                 physicsClientId=self.client)
        for _ in range(360):
            self.drone.apply_velocity_control(2, 0, 0, 0)
            p.stepSimulation(physicsClientId=self.client)

        position, _ = p.getBasePositionAndOrientation(self.drone.body_id, physicsClientId=self.client)
        self.assertAlmostEqual(position[0], 1 - self.drone.radius, places=2)
        self.assertTrue(p.getContactPoints(self.drone.body_id, wall, physicsClientId=self.client))
