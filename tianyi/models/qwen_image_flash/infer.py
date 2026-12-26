"""Generate images with NVIDIA Qwen-Image-Flash."""

from pathlib import Path

import torch
from diffusers import QwenImagePipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).with_name("config.json")


def load_pipeline(config, *, before_offload=None, offload_device="cuda"):
    checkpoint = snapshot_download(**config["checkpoint"])
    pipe = QwenImagePipeline.from_pretrained(
        checkpoint,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        local_files_only=True,
    )
    if before_offload is not None:
        before_offload(pipe)
    pipe.enable_sequential_cpu_offload(device=offload_device)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
