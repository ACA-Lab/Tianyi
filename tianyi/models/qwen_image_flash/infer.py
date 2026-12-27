"""Generate images with NVIDIA Qwen-Image-Flash."""

from pathlib import Path

import torch
from diffusers import QwenImagePipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).with_name("config.json")


def create_pipeline(config, pipeline_class):
    checkpoint = snapshot_download(**config["checkpoint"])
    return pipeline_class.from_pretrained(
        checkpoint,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        local_files_only=True,
    )


def load_pipeline(config, *, before_offload=None):
    pipe = create_pipeline(config, QwenImagePipeline)
    if before_offload is not None:
        before_offload(pipe)
    pipe.enable_sequential_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
