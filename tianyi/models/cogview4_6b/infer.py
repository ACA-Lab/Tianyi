"""Generate images with CogView4 6B."""

from pathlib import Path

import torch
from diffusers import CogView4Pipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device=None):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    pipe = CogView4Pipeline.from_pretrained(
        snapshot,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        use_safetensors=True,
    )
    pipe.enable_model_cpu_offload(device=device)
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
