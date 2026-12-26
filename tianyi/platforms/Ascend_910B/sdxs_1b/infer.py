from functools import partial

from tianyi.models.sdxs_1b.infer import load_pipeline
from tianyi.platforms.Ascend_910B.noise import initial_noise
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("sdxs_1b", load_pipeline, draw=partial(initial_noise, channels=32, scale=16))
