"""Edit images with QuantFunc's Nunchaku Qwen-Image-Edit-2511 on MLU590."""

from pathlib import Path

from diffusers import QwenImageEditPlusPipeline
from nunchaku.models.linear import AWQW4A16Linear, SVDQW4A4Linear
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.nunchaku_qwen_edit import (
    QwenTransformerWithTextLengths,
    load_pipeline,
)
from tianyi.platforms.MLU_590.precision import set_precision

from .ops import awq_forward, svd_forward

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/quantfunc_nunchaku_qwen_image_edit_2511/config.json"
)


def load_mlu_pipeline(config, *, pipeline_class=QwenImageEditPlusPipeline):
    set_precision()
    SVDQW4A4Linear.forward = svd_forward
    AWQW4A16Linear.forward = awq_forward
    return load_pipeline(
        config,
        pipeline_class=pipeline_class,
        transformer_class=QwenTransformerWithTextLengths,
        device="mlu:0",
    )


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    sample_image(pipe, request, sampling, [image], generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_mlu_pipeline, edit, CONFIG, __doc__)
