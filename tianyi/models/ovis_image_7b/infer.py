"""Generate an image with Ovis-Image-7B."""

from pathlib import Path

import torch
from diffusers import OvisImagePipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    torch.set_num_threads(4)
    model = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    pipe = OvisImagePipeline.from_pretrained(
        model, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.enable_model_cpu_offload(device=device)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
