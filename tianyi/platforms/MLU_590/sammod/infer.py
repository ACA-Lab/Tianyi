"""Generate images with Sammod on one MLU590."""

import torch

from tianyi.platforms.MLU_590.sd15_diffusers import load_pretrained
from tianyi.platforms.MLU_590.sdxl_philox import generate_from_first_draw, run

if __name__ == "__main__":
    torch.set_num_threads(4)
    run(
        "sammod",
        __doc__,
        loader=load_pretrained,
        generate_image_fn=generate_from_first_draw,
    )
