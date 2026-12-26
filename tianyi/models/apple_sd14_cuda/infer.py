"""Generate images with the CUDA checkpoint linked by the Apple SD 1.4 release."""

from pathlib import Path

import torch
from diffusers import (
    AutoencoderKL,
    PNDMScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from transformers import CLIPTextModel, CLIPTokenizer

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    checkpoint = download_files(**config["checkpoint"])
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    return StableDiffusionPipeline(
        vae=AutoencoderKL.from_pretrained(checkpoint / "vae", **options),
        unet=UNet2DConditionModel.from_pretrained(checkpoint / "unet", **options),
        text_encoder=CLIPTextModel.from_pretrained(
            checkpoint / "text_encoder", **options
        ),
        tokenizer=CLIPTokenizer.from_pretrained(
            checkpoint / "tokenizer", local_files_only=True
        ),
        scheduler=PNDMScheduler(**config["scheduler"]),
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    ).to(device)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
