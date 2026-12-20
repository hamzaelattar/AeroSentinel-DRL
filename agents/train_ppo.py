# Avoid loading the full TensorFlow runtime alongside PyTorch.
import tensorboard.compat

tensorboard.compat.notf = True

from agents.training import main
from stable_baselines3 import PPO


if __name__ == "__main__":
    main("ppo", PPO)
