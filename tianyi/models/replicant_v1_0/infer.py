"""Generate images with Replicant v1.0."""

from pathlib import Path

import torch
from diffusers import PNDMScheduler, StableDiffusionPipeline
from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    checkpoint = hf_hub_download(**config["checkpoint"])
    base = download_files(**config["pipeline_config"])
    pipe = StableDiffusionPipeline.from_single_file(
        checkpoint, config=str(base), local_files_only=True, torch_dtype=torch.float16
    )
    pipe.scheduler = PNDMScheduler.from_config(config["scheduler"])
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
