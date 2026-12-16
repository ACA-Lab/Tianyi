"""Generate images with the FLUX Dreamscape LoRA on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import peft.tuners.lora.model as lora
from diffusers.pipelines.flux import pipeline_flux

from tianyi.models.flux_dreamscape import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._philox import flux_randn_tensor

if __name__ == "__main__":
    # Keep the BF16 adapter independent of CUDA bitsandbytes kernels.
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    with patch.object(pipeline_flux, "randn_tensor", flux_randn_tensor):
        run_cli(
            infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
        )
