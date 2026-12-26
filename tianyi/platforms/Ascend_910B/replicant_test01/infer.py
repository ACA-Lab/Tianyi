from functools import partial

from diffusers import PNDMScheduler

from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main(
        "replicant_test01",
        partial(load_embedded_single_file, scheduler_class=PNDMScheduler),
    )
