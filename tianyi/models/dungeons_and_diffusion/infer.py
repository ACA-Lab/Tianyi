"""Run Dungeons-and-Diffusion on a CUDA GPU."""

from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from huggingface_hub import hf_hub_download

from tianyi.models.text_to_image import generate_image as generate_image
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    repo = config["checkpoint"]
    index = hf_hub_download(**repo, filename="model_index.json")
    for filename in config["component_files"]:
        hf_hub_download(**repo, filename=filename)

    return StableDiffusionPipeline.from_pretrained(
        Path(index).parent,
        local_files_only=True,
        torch_dtype=torch.float16,
        use_safetensors=True,
        safety_checker=None,
        feature_extractor=None,
    ).to(device)


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
