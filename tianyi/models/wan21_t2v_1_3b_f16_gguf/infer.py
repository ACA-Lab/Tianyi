"""Generate video with the native F16 GGUF Wan2.1 transformer."""

from pathlib import Path

import torch
from diffusers import (
    AutoencoderKLWan,
    GGUFQuantizationConfig,
    WanPipeline,
    WanTransformer3DModel,
)
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import UMT5EncoderModel

from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    base = snapshot_download(**config["checkpoint"])
    transformer = WanTransformer3DModel.from_single_file(
        hf_hub_download(**config["transformer"]),
        config=base,
        subfolder="transformer",
        local_files_only=True,
        torch_dtype=torch.float16,
        quantization_config=GGUFQuantizationConfig(compute_dtype=torch.float16),
    )
    text_encoder = UMT5EncoderModel.from_pretrained(
        base, subfolder="text_encoder", torch_dtype=torch.bfloat16
    )
    vae = AutoencoderKLWan.from_pretrained(
        base, subfolder="vae", torch_dtype=torch.float32
    )
    vae.enable_tiling()
    vae.enable_slicing()
    return WanPipeline.from_pretrained(
        base,
        transformer=transformer,
        text_encoder=text_encoder,
        vae=vae,
        torch_dtype=torch.float16,
    )


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"))
