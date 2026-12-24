"""Generate with the author's Stable Diffusion 3.5 Small preview pipeline."""

from pathlib import Path

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download
from pipeline_stable_diffusion_3_S import StableDiffusion3SPipeline

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    pipe = StableDiffusion3SPipeline.from_pretrained(
        snapshot_download(**config["checkpoint"]),
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        local_files_only=True,
    )
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(**config["scheduler"])
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
