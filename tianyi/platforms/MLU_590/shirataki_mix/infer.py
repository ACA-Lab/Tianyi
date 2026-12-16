"""Generate a ShiratakiMix image on MLU590."""

import torch

from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import generate_from_first_draw, run


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.shirataki_mix.infer import load_pipeline as load_shirataki

    torch.set_num_threads(4)
    pipe = load_shirataki(config, device="mlu:0")
    use_centered_group_norm(pipe.unet)
    use_centered_group_norm(pipe.vae)
    return pipe


if __name__ == "__main__":
    run(
        "shirataki_mix",
        __doc__,
        loader=load_pipeline,
        generate_image_fn=generate_from_first_draw,
    )
