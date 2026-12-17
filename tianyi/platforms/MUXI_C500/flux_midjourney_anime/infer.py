"""Generate images with the FLUX Midjourney Anime LoRA on MetaX C500."""

from unittest.mock import patch

from diffusers.pipelines.flux import pipeline_flux

from tianyi.models.flux_midjourney_anime.infer import main
from tianyi.platforms.MUXI_C500.openfree_flux_pepe.infer import initial_noise

if __name__ == "__main__":
    with patch.object(pipeline_flux, "randn_tensor", initial_noise):
        main()
