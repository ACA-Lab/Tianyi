"""Generate images with the validated CyberRealistic V6 checkpoint."""

from pathlib import Path

import torch
from diffusers import PNDMScheduler, StableDiffusionPipeline
from huggingface_hub import hf_hub_download
from transformers import CLIPTextModel, CLIPTokenizer

from tianyi.models.modelscope_files import download_files
from tianyi.models.stable_diffusion import sd15_config_directory
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    checkpoint = hf_hub_download(**config["checkpoint"])
    clip = download_files(**config["clip"])
    text_encoder = CLIPTextModel.from_pretrained(
        clip / "text_encoder", torch_dtype=torch.float16, local_files_only=True
    )
    tokenizer = CLIPTokenizer.from_pretrained(clip / "tokenizer", local_files_only=True)
    return StableDiffusionPipeline.from_single_file(
        checkpoint,
        config=str(sd15_config_directory()),
        scheduler=PNDMScheduler.from_config(config["scheduler"]),
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=True,
        torch_dtype=torch.float16,
        local_files_only=True,
    ).to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
