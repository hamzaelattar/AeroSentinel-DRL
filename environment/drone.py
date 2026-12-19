from math import isfinite
from pathlib import Path

import numpy as np
import pybullet as p
import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "drone.yaml"


def _limit_norm(vector, maximum):
    magnitude = np.linalg.norm(vector)
    if magnitude > maximum:
        return vector * (maximum / magnitude)
    return vector


class Drone:
    """A rigid body with a velocity controller independent of the command source."""

    COLLISION_GROUP = 1 << 8

    def __init__(self, client_id, position, yaw=0.0, config_path=None):
        with open(DEFAULT_CONFIG if config_path is None else config_path, encoding="utf-8") as file:
            self.config = yaml.safe_load(file)

        self.client_id = client_id
        self.mass = self.config["drone"]["mass"]
        self.radius = self.config["drone"]["radius"]
        self._controller = self.config["controller"]
        values = (self.mass, self.radius, *self._controller.values())
        if any(not isfinite(value) or value <= 0 for value in values):
            raise ValueError("Drone mass, radius and controller parameters must be finite and positive.")

        collider = p.createCollisionShape(p.GEOM_SPHERE, radius=self.radius, physicsClientId=client_id)
        visual = p.createVisualShape(
            p.GEOM_BOX, halfExtents=(0.82 * self.radius, 0.52 * self.radius, 0.22 * self.radius),
            rgbaColor=(0.13, 0.50, 0.79, 1), physicsClientId=client_id,
        )
        self.body_id = p.createMultiBody(
            baseMass=self.mass, baseCollisionShapeIndex=collider, baseVisualShapeIndex=visual,
            basePosition=position, baseOrientation=p.getQuaternionFromEuler((0, 0, yaw)),
            physicsClientId=client_id,
        )
        # Give ray sensors a filter for the drone while retaining physical contacts.
        p.setCollisionFilterGroupMask(self.body_id, -1, self.COLLISION_GROUP, -1, physicsClientId=client_id)
        p.changeDynamics(self.body_id, -1, linearDamping=0, angularDamping=0, physicsClientId=client_id)
        self._inertia = p.getDynamicsInfo(self.body_id, -1, physicsClientId=client_id)[2][0]

    def apply_velocity_control(self, vx, vy, vz, yaw_rate):
        """Apply one controller update before stepSimulation.

        Velocities are in world axes in m/s and yaw rate is about world +Z in rad/s.
        """
        command = np.asarray((vx, vy, vz, yaw_rate), dtype=float)
        if command.shape != (4,) or not np.all(np.isfinite(command)):
            raise ValueError("Velocity control requires four finite scalar commands.")

        body, client = self.body_id, self.client_id
        position, orientation = p.getBasePositionAndOrientation(body, physicsClientId=client)
        linear, angular = p.getBaseVelocity(body, physicsClientId=client)
        gains = self._controller

        acceleration = _limit_norm(gains["velocity_gain"] * (command[:3] - linear), gains["max_acceleration"])
        parameters = p.getPhysicsEngineParameters(physicsClientId=client)
        gravity = np.array([parameters[f"gravityAcceleration{axis}"] for axis in "XYZ"])
        force = self.mass * (acceleration - gravity)
        p.applyExternalForce(body, -1, force, position, p.WORLD_FRAME, physicsClientId=client)

        rotation = p.getMatrixFromQuaternion(orientation)
        # Cross product of the body's up axis and world +Z brings the body level.
        level_error = np.array((rotation[5], -rotation[2], 0))
        angular_error = np.array((0, 0, command[3])) - angular
        angular_acceleration = _limit_norm(
            gains["attitude_gain"] * level_error + gains["angular_velocity_gain"] * angular_error,
            gains["max_angular_acceleration"],
        )
        p.applyExternalTorque(body, -1, self._inertia * angular_acceleration, p.WORLD_FRAME, physicsClientId=client)
