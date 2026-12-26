"""Generate images with Jovie’s MJ5 FLUX LoRA on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/jovie_flux_mj5/config.json"


def load_pipeline(config):
    prepare_runtime()
    # Use Transformers’ T5 RMSNorm in place of the fused Apex kernel.
    sys.modules["apex.normalization"] = None

    import peft.tuners.lora.model as lora
    import torch

    from tianyi.models.flux_lora_fp16 import load_pipeline as load_flux

    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    torch.set_num_threads(4)
    return load_flux(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
