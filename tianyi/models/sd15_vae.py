"""Build the SD1.5 pipeline used to benchmark the original fine-tuned VAEs."""

from pathlib import Path

import torch
from diffusers import AutoencoderKL, UniPCMultistepScheduler
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.stable_diffusion import load_single_file


def load_pipeline(config, device="cuda:0"):
    vae_config = hf_hub_download(**config["vae_config"])
    vae = AutoencoderKL.from_single_file(
        hf_hub_download(**config["vae"]),
        config=str(Path(vae_config).parent),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    checkpoint = config["checkpoint"]
    pipeline_config = snapshot_download(
        checkpoint["repo_id"],
        revision=checkpoint["revision"],
        allow_patterns=(
            "model_index.json",
            "*/config.json",
            "scheduler/scheduler_config.json",
            "feature_extractor/preprocessor_config.json",
        ),
    )
    pipe = load_single_file(
        config, device=device, pipeline_config=pipeline_config, vae=vae
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, timestep_spacing="linspace"
    )
    return pipe
