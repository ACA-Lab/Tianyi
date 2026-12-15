"""Produce a scene-linear OpenEXR image and a tonemapped PNG on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import peft.tuners.lora.model as lora
from diffusers.pipelines.flux2 import pipeline_flux2_klein

from tianyi.models.image_to_image import run_cli
from tianyi.models.lumipic_hdr import infer
from tianyi.platforms.MUXI_C500.openfree_flux_pepe.infer import initial_noise

if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    with patch.object(pipeline_flux2_klein, "randn_tensor", initial_noise):
        run_cli(
            infer.load_pipeline,
            infer.edit,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )
