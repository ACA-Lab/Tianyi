"""Generate 512 × 512 images with HLL-5b on MLU590."""

import torch

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import generate_from_first_draw, run


def load_pipeline(config):
    prepare_runtime()
    from diffusers import PNDMScheduler

    from tianyi.models.stable_diffusion import load_single_file

    torch.set_num_threads(4)
    return load_single_file(config, device="mlu:0", scheduler_class=PNDMScheduler)


if __name__ == "__main__":
    run(
        "hll_5b",
        __doc__,
        loader=load_pipeline,
        generate_image_fn=generate_from_first_draw,
    )
