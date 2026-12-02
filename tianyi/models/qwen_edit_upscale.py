"""Load the StarsFriday upscaling adapters using the original Qwen edit pipeline."""

import torch
from diffusers import QwenImageEditPipeline

from tianyi.models.kontext_dev.model import apply_lora


def load_pipeline(config):
    pipe = QwenImageEditPipeline.from_pretrained(
        config["base"]["repo_id"], revision=config["base"]["revision"]
    )
    pipe.to(torch.bfloat16)
    apply_lora(pipe, config["lora"])
    pipe.enable_sequential_cpu_offload()
    return pipe
