"""Generate images with EveryJourney SDXL 0.9 on MLU590."""

import torch

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import generate_from_first_draw, run


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl

    torch.set_num_threads(4)
    return load_sdxl(config, device="mlu:0")


if __name__ == "__main__":
    run(
        "everyjourney_sdxl_0_9",
        __doc__,
        loader=load_pipeline,
        generate_image_fn=generate_from_first_draw,
    )
