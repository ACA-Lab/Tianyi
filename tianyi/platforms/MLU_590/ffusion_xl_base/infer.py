"""Generate images with FFusionXL BASE on MLU590."""

from functools import partial

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import generate, run


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl

    return load_sdxl(config, device="mlu:0")


if __name__ == "__main__":
    run(
        "ffusion_xl_base",
        __doc__,
        loader=load_pipeline,
        generate_image_fn=partial(generate, positive_zero=True),
    )
