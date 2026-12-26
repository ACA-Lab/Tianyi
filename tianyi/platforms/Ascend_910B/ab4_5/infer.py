from functools import partial

from diffusers import KDPM2AncestralDiscreteScheduler

from tianyi.models.stable_diffusion import load_single_file
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    loader = partial(load_single_file, scheduler_class=KDPM2AncestralDiscreteScheduler)
    main("ab4_5", loader, exact_geglu=False)
