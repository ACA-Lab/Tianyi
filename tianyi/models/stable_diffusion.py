"""Load a Diffusers Stable Diffusion checkpoint from the files used for inference."""

from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from huggingface_hub import hf_hub_download


def load_pipeline(config, device="cuda:0"):
    repo = config["checkpoint"]
    index = hf_hub_download(**repo, filename="model_index.json")
    for filename in config["component_files"]:
        hf_hub_download(**repo, filename=filename)
    return StableDiffusionPipeline.from_pretrained(
        Path(index).parent,
        local_files_only=True,
        torch_dtype=torch.float16,
        **config["load_options"],
    ).to(device)
