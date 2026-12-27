"""Edit an image with the image and text branches of Versatile Diffusion."""

from pathlib import Path

import torch
from diffusers import (
    AutoencoderKL,
    DDIMScheduler,
    UNet2DConditionModel,
    VersatileDiffusionDualGuidedPipeline,
)
from diffusers.models.transformers.dual_transformer_2d import DualTransformer2DModel
from diffusers.pipelines.deprecated.versatile_diffusion.modeling_text_unet import (
    UNetFlatConditionModel,
)
from PIL import Image
from transformers import (
    CLIPImageProcessor,
    CLIPTextModelWithProjection,
    CLIPTokenizer,
    CLIPVisionModelWithProjection,
)

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli


def omit_null_encoder_mask(module, args, kwargs):
    # The current UNet passes this optional kwarg to the older dual-attention block.
    if kwargs.pop("encoder_attention_mask", None) is not None:
        raise ValueError(
            "Versatile Diffusion's dual attention does not support an encoder attention mask."
        )
    return args, kwargs


def load_pipeline(config, device="cuda:0"):
    source = config["repo_id"]
    options = {"revision": config["revision"]}
    weights = {**options, "torch_dtype": torch.float16}
    pipe = VersatileDiffusionDualGuidedPipeline(
        tokenizer=CLIPTokenizer.from_pretrained(
            source, subfolder="tokenizer", **options
        ),
        image_feature_extractor=CLIPImageProcessor.from_pretrained(
            source, subfolder="image_feature_extractor", **options
        ),
        text_encoder=CLIPTextModelWithProjection.from_pretrained(
            source, subfolder="text_encoder", **weights
        ),
        image_encoder=CLIPVisionModelWithProjection.from_pretrained(
            source, subfolder="image_encoder", **weights
        ),
        image_unet=UNet2DConditionModel.from_pretrained(
            source, subfolder="image_unet", **weights
        ),
        text_unet=UNetFlatConditionModel.from_pretrained(
            source, subfolder="text_unet", **weights
        ),
        vae=AutoencoderKL.from_pretrained(source, subfolder="vae", **weights),
        scheduler=DDIMScheduler.from_pretrained(
            source, subfolder="scheduler", **options
        ),
    )
    pipe.remove_unused_weights()
    for block in pipe.image_unet.modules():
        if isinstance(block, DualTransformer2DModel):
            block.register_forward_pre_hook(omit_null_encoder_mask, with_kwargs=True)
    return pipe.to(device)


def edit(pipe, request, sampling, *, generator_device="cuda:0"):
    with Image.open(request["image"]) as source:
        reference = source.convert("RGB")
    sample_image(pipe, request, sampling, reference, generator_device=generator_device)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
