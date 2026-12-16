"""Generate an anime illustration with Animagine XL 3.0 Base on MLU590."""

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import run


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl

    return load_sdxl(config, device="mlu:0")


if __name__ == "__main__":
    run("animagine_xl_3_0_base", __doc__, loader=load_pipeline)
