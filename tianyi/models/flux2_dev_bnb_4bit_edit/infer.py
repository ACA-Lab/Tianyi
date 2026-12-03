"""Edit one RGB reference with the FLUX.2 dev bitsandbytes 4-bit pipeline."""

from pathlib import Path

import torch
from diffusers import Flux2Pipeline

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_image_edit_2511.infer import edit


def load_pipeline(config):
    pipe = Flux2Pipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
