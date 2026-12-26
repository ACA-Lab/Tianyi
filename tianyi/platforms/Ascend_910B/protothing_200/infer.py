from functools import partial

import torch
from diffusers import DDIMScheduler

from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.platforms.Ascend_910B.stable_diffusion import main

load_pipeline = partial(
    load_embedded_single_file, scheduler_class=DDIMScheduler, upcast_vae=False
)

if __name__ == "__main__":
    torch.set_num_threads(4)
    main("protothing_200", load_pipeline)
