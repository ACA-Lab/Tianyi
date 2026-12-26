from functools import partial

from diffusers import PNDMScheduler

from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    loader = partial(
        load_embedded_single_file, scheduler_class=PNDMScheduler, upcast_vae=False
    )
    main("counterfeit_v3_0", loader)
