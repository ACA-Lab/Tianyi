"""Generate images with FLUX TDD-ADV."""

from pathlib import Path

import torch

from tianyi.models.diffusion_lora import _load_base
from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe, cpu_offload = _load_base(config)
    adapter = config["lora"]
    filename = adapter["filename"]
    directory = download_files(
        adapter["repo_id"], adapter["revision"], {filename: adapter["sha256"]}
    )
    pipe.load_lora_weights(str(directory), weight_name=filename)
    pipe.fuse_lora(lora_scale=config["lora_scale"])
    if cpu_offload:
        pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
