"""Edit images with the FLUX.1 Kontext FP8 checkpoint on Ascend 910B."""

from functools import partial

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.comfy_flux import (
    configure_comfy,
    load_fp8_model,
    sampler_noise,
)
from tianyi.platforms.Ascend_910B.device import use_fp32


def main():
    use_fp32()
    configure_comfy()
    from tianyi.models.flux1_kontext_dev_fp8 import infer

    with sampler_noise():
        run_cli(
            partial(infer.load_pipeline, load_model=load_fp8_model),
            infer.edit,
            infer.CONFIG,
            __doc__,
        )


if __name__ == "__main__":
    main()
