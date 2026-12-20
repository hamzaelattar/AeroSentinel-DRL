"""Optional feature extractor for LiDAR, navigation and optional motion."""
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from environment.lidar_motion import LidarMotion
from environment.observations import LIDAR_SIZE, OBSERVATION_SIZE


def _branch(inputs, widths):
    layers = []
    for width in widths:
        layers.extend((nn.Linear(inputs, width), nn.ReLU()))
        inputs = width
    return nn.Sequential(*layers)


class LidarEncoder(BaseFeaturesExtractor):
    def __init__(self, observation_space, lidar_layers, navigation_layers, motion_layers=None):
        size = OBSERVATION_SIZE + (LidarMotion.size if motion_layers else 0)
        if observation_space.shape != (size,):
            raise ValueError("The LiDAR encoder requires the DroneEnv observation layout.")
        if not lidar_layers or not navigation_layers or any(
                type(n) is not int or n <= 0 for n in lidar_layers + navigation_layers + (motion_layers or [])):
            raise ValueError("Each branch requires positive integer layer sizes.")
        width = lidar_layers[-1] + navigation_layers[-1] + (motion_layers[-1] if motion_layers else 0)
        super().__init__(observation_space, width)
        self.motion = _branch(LidarMotion.size, motion_layers) if motion_layers else None
        self.lidar = _branch(LIDAR_SIZE, lidar_layers)
        self.navigation = _branch(OBSERVATION_SIZE - LIDAR_SIZE, navigation_layers)

    def forward(self, observations):
        scan = observations[:, 10:10 + LIDAR_SIZE]
        navigation = torch.cat((observations[:, :10], observations[:, 10 + LIDAR_SIZE:OBSERVATION_SIZE]), dim=1)
        branches = [self.lidar(scan), self.navigation(navigation)]
        if self.motion is not None:
            branches.append(self.motion(observations[:, OBSERVATION_SIZE:]))
        return torch.cat(branches, dim=1)


class LocalLidarEncoder(BaseFeaturesExtractor):
    """Pool the nearest level, elevated and downward returns for a small residual actor."""

    def __init__(self, observation_space, range_fraction, ramp_fraction):
        if observation_space.shape != (OBSERVATION_SIZE,):
            raise ValueError("Expected the standard 110-input observation.")
        if not 0 < ramp_fraction <= range_fraction <= 1:
            raise ValueError("LiDAR fractions must satisfy 0 < ramp <= range <= 1.")
        super().__init__(observation_space, features_dim=4)
        self.range_fraction = range_fraction
        self.ramp_fraction = ramp_fraction

    def forward(self, observations):
        # LiDAR is normalized by its maximum range. The last two rays point up/down.
        scan = observations[:, 10:10 + LIDAR_SIZE]
        level = scan[:, :32].amin(dim=1)
        upper = torch.minimum(scan[:, 32:64].amin(dim=1), scan[:, 96])
        lower = torch.minimum(scan[:, 64:96].amin(dim=1), scan[:, 97])
        nearest = torch.minimum(level, torch.minimum(upper, lower))
        distances = torch.stack((nearest, level, upper, lower), dim=1)
        return ((self.range_fraction - distances) / self.ramp_fraction).clamp(0, 1)
