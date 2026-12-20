# Use TensorBoard's lightweight writer backend so concurrent PyTorch workers
# do not each load a second deep learning framework on machines with TensorFlow.
import tensorboard.compat

tensorboard.compat.notf = True

from agents.training import main
from sb3_contrib import RecurrentPPO


if __name__ == "__main__":
    main("recurrent_ppo", RecurrentPPO)
