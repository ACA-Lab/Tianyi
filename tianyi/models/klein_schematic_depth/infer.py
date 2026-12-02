"""Edit a reference image with the relative-depth LoRA for Klein Base 9B."""

from functools import partial
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline

from tianyi.models.flux2_klein.model import edit as edit_klein
from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import apply_lora

edit = partial(edit_klein, image_list=False, generator_device="cpu")


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = Flux2KleinPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    apply_lora(pipe, config["lora"])
    pipe.enable_sequential_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
