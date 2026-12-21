"""Short-range LiDAR features for PPO local V2."""
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from environment.observations import LIDAR_SIZE, OBSERVATION_SIZE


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
