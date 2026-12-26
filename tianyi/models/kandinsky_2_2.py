"""Compose the released Kandinsky 2.2 prior and decoder for text-to-image generation."""

from pathlib import Path

import torch
from diffusers import (
    DDPMScheduler,
    KandinskyV22CombinedPipeline,
    PriorTransformer,
    UnCLIPScheduler,
    UNet2DConditionModel,
    VQModel,
)
from huggingface_hub import snapshot_download
from transformers import (
    CLIPImageProcessor,
    CLIPTextModelWithProjection,
    CLIPTokenizer,
    CLIPVisionModelWithProjection,
)


def load_pipeline(config, *, device="cuda:0"):
    prior = Path(snapshot_download(**config["prior"]))
    decoder = Path(snapshot_download(**config["decoder"]))
    weights = {"torch_dtype": torch.float16, "local_files_only": True}
    prior_scheduler = (
        UnCLIPScheduler.from_config(config["prior_scheduler"])
        if "prior_scheduler" in config
        else UnCLIPScheduler.from_pretrained(prior / "scheduler", local_files_only=True)
    )
    decoder_scheduler = (
        DDPMScheduler.from_config(config["decoder_scheduler"])
        if "decoder_scheduler" in config
        else DDPMScheduler.from_pretrained(decoder / "scheduler", local_files_only=True)
    )
    return KandinskyV22CombinedPipeline(
        unet=UNet2DConditionModel.from_pretrained(decoder / "unet", **weights),
        movq=VQModel.from_pretrained(decoder / "movq", **weights),
        scheduler=decoder_scheduler,
        prior_prior=PriorTransformer.from_pretrained(prior / "prior", **weights),
        prior_image_encoder=CLIPVisionModelWithProjection.from_pretrained(
            prior / "image_encoder", **weights
        ),
        prior_text_encoder=CLIPTextModelWithProjection.from_pretrained(
            prior / "text_encoder", **weights
        ),
        prior_tokenizer=CLIPTokenizer.from_pretrained(
            prior / "tokenizer", local_files_only=True
        ),
        prior_scheduler=prior_scheduler,
        prior_image_processor=CLIPImageProcessor.from_pretrained(
            prior / "image_processor", local_files_only=True
        ),
    ).to(device)
