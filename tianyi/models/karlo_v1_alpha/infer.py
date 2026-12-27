"""Generate images with Karlo v1 Alpha."""

from functools import partial
from pathlib import Path

import torch
from diffusers import UnCLIPPipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    pipe = UnCLIPPipeline.from_pretrained(
        snapshot, torch_dtype=torch.float16, use_safetensors=True, local_files_only=True
    )
    for stage in (pipe.super_res_first, pipe.super_res_last):
        stage.register_to_config(sample_size=config["output_size"])
    return pipe.to(device)


def main(*, device="cuda:0"):
    run_cli(
        partial(load_pipeline, device=device),
        Path(__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
