"""Generate with the uint4, rank-32 SDNQ checkpoint of Z-Image-Turbo."""

from pathlib import Path

import sdnq  # noqa: F401 - registers SDNQ with Diffusers and Transformers
import torch
from diffusers import ZImagePipeline

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device=None):
    torch.set_num_threads(4)
    pipe = ZImagePipeline.from_pretrained(
        download_files(**config["checkpoint"]),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.enable_model_cpu_offload(device=device)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
