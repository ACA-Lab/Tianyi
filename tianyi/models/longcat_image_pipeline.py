"""Load the LongCat-Image family with A100 model CPU offload."""

import torch
from diffusers import LongCatImagePipeline
from huggingface_hub import snapshot_download


def load_pipeline(config):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    pipe = LongCatImagePipeline.from_pretrained(
        snapshot, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.enable_model_cpu_offload(gpu_id=0)
    return pipe
