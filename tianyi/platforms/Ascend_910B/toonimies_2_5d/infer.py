from functools import partial

from diffusers import PNDMScheduler

from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    with fp32_attention():
        main(
            "toonimies_2_5d",
            partial(load_embedded_single_file, scheduler_class=PNDMScheduler),
        )
