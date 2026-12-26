"""Generate images with the FLUX Rolls-Royce LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.platforms.MLU_590.flux_model_offload import prepare_native_pipeline


def main():
    sys.modules["transformer_engine"] = None

    import peft.tuners.lora.model as lora
    from diffusers.models.transformers import transformer_flux

    from tianyi.models.diffusion_lora import load_pipeline
    from tianyi.models.text_to_image import run_cli
    from tianyi.platforms.MLU_590.flux_rope import rotary_tables

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    config = (
        Path(__file__).resolve().parents[3] / "models/flux_rolls_royce_lora/config.json"
    )
    run_cli(
        partial(
            load_pipeline, device="mlu:0", prepare_pipeline=prepare_native_pipeline
        ),
        config,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()
