from functools import partial

import torch

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.platforms.Ascend_910B.stable_diffusion import main

load_pipeline = partial(load_sd15_single_file, upcast_vae=False)

if __name__ == "__main__":
    torch.set_num_threads(4)
    main("cafe_instagram_unofficial", load_pipeline)
