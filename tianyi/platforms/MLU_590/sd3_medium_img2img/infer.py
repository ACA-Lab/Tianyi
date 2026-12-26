"""Edit a photograph with Stable Diffusion 3 Medium on MLU590."""

import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import draw_noise


def main():
    for module in ("apex", "bitsandbytes"):
        sys.modules[module] = None
    prepare_runtime()
    from diffusers.models.autoencoders import vae
    from diffusers.pipelines.stable_diffusion_3 import (
        pipeline_stable_diffusion_3_img2img as sd3,
    )

    from tianyi.models.sd3_medium_img2img import infer

    # VAE sampling and latent noise consume consecutive draws from the same seed.
    draw = partial(draw_noise, positive_zero=True)
    with (
        patch.object(vae, "randn_tensor", draw),
        patch.object(sd3, "randn_tensor", draw),
    ):
        run_cli(
            partial(infer.load_pipeline, device="mlu:0"),
            partial(infer.edit_resized, size=(1024, 1024), generator_device="mlu:0"),
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )


if __name__ == "__main__":
    main()
