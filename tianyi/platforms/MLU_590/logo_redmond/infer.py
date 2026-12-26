"""Generate logos with LogoRedmond on MLU590."""

import sys
from pathlib import Path
from unittest.mock import patch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_precision import apply_unet_and_vae_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/logo_redmond/config.json"


def load_pipeline(config):
    prepare_runtime()
    for module in ("bitsandbytes", "apex"):
        sys.modules[module] = None

    import peft.tuners.lora.model as lora

    from tianyi.models.diffusion_lora import load_lora_pipeline

    # The adapter uses FP16 and needs no bitsandbytes layers.
    with (
        patch.object(lora, "is_bnb_available", return_value=False),
        patch.object(lora, "is_bnb_4bit_available", return_value=False),
    ):
        pipe = load_lora_pipeline(config, device="mlu:0")
    apply_unet_and_vae_precision(pipe)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
