"""Load a Chroma1 pipeline on one MLU590."""

import torch
import torch_mlu  # noqa: F401
from diffusers import ChromaPipeline
from huggingface_hub import snapshot_download


def load_pipeline(config):
    checkpoint = snapshot_download(**config["checkpoint"])
    return ChromaPipeline.from_pretrained(
        checkpoint, torch_dtype=torch.float16, local_files_only=True
    ).to("mlu:0")
