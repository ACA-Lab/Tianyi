from functools import partial

import torch

from tianyi.platforms.Ascend_910B.noise import initial_noise
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("sdxs_512_0_9", draw=partial(initial_noise, dtype=torch.float32))
