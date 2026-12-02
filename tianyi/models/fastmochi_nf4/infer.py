"""Generate text-conditioned video with FastMochi NF4."""

from pathlib import Path

import torch
from diffusers import BitsAndBytesConfig, MochiPipeline, MochiTransformer3DModel
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    root = snapshot_download(**config["checkpoint"])
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    transformer = MochiTransformer3DModel.from_pretrained(
        root,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        quantization_config=quantization,
        device_map="cuda:0",
    )
    pipe = MochiPipeline.from_pretrained(
        root, transformer=transformer, torch_dtype=torch.bfloat16
    )
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"))
