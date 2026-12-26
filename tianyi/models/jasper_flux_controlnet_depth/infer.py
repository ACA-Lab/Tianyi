"""Generate an image with the Jasper AI FLUX depth ControlNet."""

from pathlib import Path

import torch
from diffusers import FluxControlNetModel
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from tianyi.models.flux_depth_controlnet import generate, load_pipeline
from tianyi.models.image_to_image import run_cli


def load_controlnet(config):
    control = FluxControlNetModel(
        num_layers=5, num_single_layers=0, guidance_embeds=True
    )
    weight = hf_hub_download(**config["controlnet"])
    control.load_state_dict(load_file(weight, device="cpu"), strict=True)
    return control.to(torch.bfloat16)


def load_components(config):
    return load_pipeline(config, load_controlnet(config))


if __name__ == "__main__":
    run_cli(load_components, generate, Path(__file__).with_name("config.json"), __doc__)
