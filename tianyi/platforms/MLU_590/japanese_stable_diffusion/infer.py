"""Generate images with rinna Japanese Stable Diffusion on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from diffusers import PNDMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from transformers import CLIPImageProcessor, CLIPTextModel

from tianyi.models.japanese_stable_diffusion.infer import load_tokenizer, load_vae
from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    base = download_files(**config["checkpoint"])
    options = dict(
        torch_dtype=torch.float16, use_safetensors=True, local_files_only=True
    )
    scheduler = PNDMScheduler.from_pretrained(base / "scheduler", local_files_only=True)
    pipe = StableDiffusionPipeline(
        vae=load_vae(base / "vae", expected_renames=16).float(),
        text_encoder=CLIPTextModel.from_pretrained(base / "text_encoder", **options),
        tokenizer=load_tokenizer(base / "tokenizer"),
        unet=UNet2DConditionModel.from_pretrained(base / "unet", **options),
        scheduler=PNDMScheduler.from_config(scheduler.config),
        safety_checker=None,
        feature_extractor=CLIPImageProcessor.from_pretrained(
            base / "feature_extractor", local_files_only=True
        ),
    )
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
