"""Build AltDiffusion from the component classes in the published model index."""

from pathlib import Path

import torch
from diffusers import AutoencoderKL, PNDMScheduler, UNet2DConditionModel
from diffusers.pipelines.deprecated.alt_diffusion import (
    AltDiffusionPipeline,
    RobertaSeriesModelWithTransformation,
)
from diffusers.pipelines.stable_diffusion.safety_checker import (
    StableDiffusionSafetyChecker,
)
from huggingface_hub import snapshot_download
from transformers import CLIPImageProcessor, XLMRobertaTokenizer


def load_pipeline(config, *, device="cuda:0"):
    torch.set_num_threads(4)
    model = Path(
        snapshot_download(
            **config["checkpoint"], allow_patterns=config["component_files"]
        )
    )
    weights = {"torch_dtype": torch.float16, "local_files_only": True}
    safety_checker = None
    feature_extractor = None
    if config["safety_checker"]:
        safety_checker = StableDiffusionSafetyChecker.from_pretrained(
            model / "safety_checker", **weights
        )
        feature_extractor = CLIPImageProcessor.from_pretrained(
            model / "feature_extractor", local_files_only=True
        )
    return AltDiffusionPipeline(
        vae=AutoencoderKL.from_pretrained(model / "vae", **weights),
        text_encoder=RobertaSeriesModelWithTransformation.from_pretrained(
            model / "text_encoder", **weights
        ),
        tokenizer=XLMRobertaTokenizer.from_pretrained(
            model / "tokenizer", local_files_only=True
        ),
        unet=UNet2DConditionModel.from_pretrained(model / "unet", **weights),
        scheduler=PNDMScheduler.from_pretrained(
            model / "scheduler", local_files_only=True
        ),
        safety_checker=safety_checker,
        feature_extractor=feature_extractor,
    ).to(device)
