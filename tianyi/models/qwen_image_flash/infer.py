"""Generate images with NVIDIA Qwen-Image-Flash."""

from pathlib import Path

import torch
from diffusers import QwenImagePipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    checkpoint = snapshot_download(**config["checkpoint"])
    pipe = QwenImagePipeline.from_pretrained(
        checkpoint,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        local_files_only=True,
    )
    pipe.enable_sequential_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
