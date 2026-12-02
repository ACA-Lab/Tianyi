"""Generate an image with the Shakker Labs FLUX depth ControlNet."""

from pathlib import Path

import torch
from diffusers import FluxControlNetModel

from tianyi.models.flux_depth_controlnet import generate, load_pipeline
from tianyi.models.image_to_image import run_cli


def load_components(config):
    source = config["controlnet"]
    control = FluxControlNetModel.from_pretrained(
        source["repo_id"],
        revision=source["revision"],
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    )
    return load_pipeline(config, control)


if __name__ == "__main__":
    run_cli(load_components, generate, Path(__file__).with_name("config.json"), __doc__)
