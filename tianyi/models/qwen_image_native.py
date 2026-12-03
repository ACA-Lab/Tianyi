"""Load a complete BF16 Qwen-Image release on one A100."""

import torch
from diffusers import DiffusionPipeline
from huggingface_hub import snapshot_download


def load_pipeline(config):
    source = snapshot_download(**config["checkpoint"])
    pipe = DiffusionPipeline.from_pretrained(
        source, torch_dtype=torch.bfloat16, use_safetensors=True, local_files_only=True
    )
    pipe.enable_sequential_cpu_offload()
    return pipe
