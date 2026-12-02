"""Edit an RGB image with Qwen Image Edit."""

from pathlib import Path

import torch
from diffusers import QwenImageEditPipeline

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import edit_rgb as edit


def load_pipeline(config):
    pipe = QwenImageEditPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    pipe.enable_sequential_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
