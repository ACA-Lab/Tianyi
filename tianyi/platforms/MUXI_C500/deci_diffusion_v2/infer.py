"""Generate images with DeciDiffusion v2.0."""

import runpy
from pathlib import Path

import torch
from diffusers import AutoencoderKL
from diffusers.pipelines.stable_diffusion.safety_checker import (
    StableDiffusionSafetyChecker,
)
from huggingface_hub import snapshot_download
from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).with_name("config.json")


def load_pipeline(config, device="cuda:0"):
    root = Path(
        snapshot_download(**config["checkpoint"], allow_patterns=config["files"])
    )
    pipeline = runpy.run_path(str(root / "pipeline.py"))["DeciDiffusionPipeline"]

    def load(model, name):
        return model.from_pretrained(
            root, subfolder=name, torch_dtype=torch.float16, use_safetensors=True
        )

    # The constructor creates its own scheduler and an untrained FlexibleUNet.
    pipe = pipeline(
        vae=load(AutoencoderKL, "vae"),
        text_encoder=load(CLIPTextModel, "text_encoder"),
        tokenizer=CLIPTokenizer.from_pretrained(root / "tokenizer"),
        feature_extractor=CLIPImageProcessor.from_pretrained(
            root / "feature_extractor"
        ),
        safety_checker=load(StableDiffusionSafetyChecker, "safety_checker"),
        unet=None,
        scheduler=None,
    )
    pipe.unet = load(type(pipe.unet), "flexible_unet")
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
