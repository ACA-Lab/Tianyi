"""Generate images with the original UnfilteredAI NSFW-gen SDXL components."""

from pathlib import Path

import torch
from diffusers import (
    EulerAncestralDiscreteScheduler,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from huggingface_hub import snapshot_download
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0", variant="fp16", add_watermarker=None):
    root = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    weights = {
        "torch_dtype": torch.float16,
        "use_safetensors": True,
        "local_files_only": True,
    }
    # The published model index contains invalid JSON.
    vae = Float32Decoder.from_pretrained(
        root, subfolder="vae", variant=variant, **weights
    ).float()
    vae.register_to_config(force_upcast=False)
    return StableDiffusionXLPipeline(
        vae=vae,
        unet=UNet2DConditionModel.from_pretrained(
            root, subfolder="unet", variant=variant, **weights
        ),
        text_encoder=CLIPTextModel.from_pretrained(
            root, subfolder="text_encoder", **weights
        ),
        text_encoder_2=CLIPTextModelWithProjection.from_pretrained(
            root, subfolder="text_encoder_2", **weights
        ),
        tokenizer=CLIPTokenizer.from_pretrained(
            root, subfolder="tokenizer", local_files_only=True
        ),
        tokenizer_2=CLIPTokenizer.from_pretrained(
            root, subfolder="tokenizer_2", local_files_only=True
        ),
        scheduler=EulerAncestralDiscreteScheduler.from_pretrained(
            root, subfolder="scheduler", local_files_only=True
        ),
        feature_extractor=None,
        image_encoder=None,
        add_watermarker=add_watermarker,
    ).to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
