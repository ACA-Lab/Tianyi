from functools import partial

from diffusers import DDIMScheduler

from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    loader = partial(
        load_embedded_single_file, scheduler_class=DDIMScheduler, upcast_vae=False
    )
    main("foto_assisted_diffusion_v0", loader)
