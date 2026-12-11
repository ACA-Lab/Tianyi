"""Generate images with SDXL Wrong LoRA on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.sdxl_initial_noise import generate_with_cuda_noise

CONFIG = Path(__file__).resolve().parents[3] / "models/sdxl_wrong_lora/config.json"


def load_pipeline(config):
    from diffusers import AutoencoderKL
    from huggingface_hub import snapshot_download
    from peft.tuners.lora import model as peft_lora

    from tianyi.models.sdxl_lora import load_pipeline as load_sdxl_lora

    peft_lora.is_bnb_available = lambda: False
    peft_lora.is_bnb_4bit_available = lambda: False
    vae = AutoencoderKL.from_pretrained(
        snapshot_download(**config["vae"]),
        torch_dtype=torch.float16,
        local_files_only=True,
        use_safetensors=True,
    )
    pipe = load_sdxl_lora(config, "mlu:0", vae=vae, add_watermarker=False)
    torch.set_num_threads(8)
    return pipe


def main():
    for name in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[name] = None
    set_precision()
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate_with_cuda_noise,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()
