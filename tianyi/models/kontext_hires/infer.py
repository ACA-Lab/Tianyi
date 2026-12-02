"""Edit an RGB source with Kontext HiRes."""

from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import apply_lora, edit, load_base


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = load_base()
    pipe.enable_model_cpu_offload()
    apply_lora(pipe, config["lora"])
    return pipe, ""


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
