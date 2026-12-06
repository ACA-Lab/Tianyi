"""Generate images with the SD3.5 Large Photorealistic LoRA on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.sd35_large_photorealistic_lora.infer import load_components
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.t5 import use_weight_dtype_for_norms

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/sd35_large_photorealistic_lora/config.json"
)


def load_pipeline(config):
    pipe = load_components(config, use_safetensors=True)
    pipe.fuse_lora(lora_scale=1.0)
    use_weight_dtype_for_norms(pipe.text_encoder_3)
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
