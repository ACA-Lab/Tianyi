"""Generate images with Karlo v1 Alpha."""

from pathlib import Path

import torch
from diffusers import UnCLIPPipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    pipe = UnCLIPPipeline.from_pretrained(
        snapshot, torch_dtype=torch.float16, use_safetensors=True, local_files_only=True
    )
    for stage in (pipe.super_res_first, pipe.super_res_last):
        stage.register_to_config(sample_size=config["output_size"])
    return pipe.to("cuda:0")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
