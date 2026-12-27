from functools import partial

from tianyi.models.stable_diffusion_xl import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("pony_diffusion_v6_xl", partial(load_pipeline, upcast_vae=True))
