"""Edit images with Benjamin Paine's Stable Diffusion 1.5 on MetaX C500."""

from functools import partial
from runpy import run_module
from unittest.mock import patch

from diffusers.models.autoencoders import vae
from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion_img2img

from tianyi.platforms.MUXI_C500.eimis_anime_diffusion_img2img.infer import draw

if __name__ == "__main__":
    # The VAE draws the posterior first. PNDM uses the next Philox block.
    with (
        patch.object(vae, "randn_tensor", partial(draw, 0)),
        patch.object(
            pipeline_stable_diffusion_img2img, "randn_tensor", partial(draw, 4)
        ),
    ):
        run_module(
            "tianyi.models.benjamin_paine_sd15_img2img.infer", run_name="__main__"
        )
