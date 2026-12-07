"""Generate images with the Midjourney Mix2 FLUX LoRA on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

from diffusers.pipelines.flux import pipeline_flux

from tianyi.models.diffusion_lora import load_pipeline
from tianyi.models.strangerzone_flux_midjourney_mix2 import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._philox import flux_randn_tensor

if __name__ == "__main__":
    with patch.object(pipeline_flux, "randn_tensor", flux_randn_tensor):
        run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
