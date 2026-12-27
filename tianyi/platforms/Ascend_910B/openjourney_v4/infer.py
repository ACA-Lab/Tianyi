from functools import partial

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("openjourney_v4", partial(load_pipeline, upcast_vae=True))
