from functools import partial

from diffusers import EulerDiscreteScheduler

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main(
        "anything_f222_elysium",
        partial(load_sd15_single_file, scheduler_class=EulerDiscreteScheduler),
    )
