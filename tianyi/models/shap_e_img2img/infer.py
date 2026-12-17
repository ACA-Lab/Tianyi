"""Generate native Shap-E turntable views from a reference image."""

from pathlib import Path

import torch
from diffusers import ShapEImg2ImgPipeline
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.shap_e.infer import generate

CONFIG = Path(__file__).with_name("config.json")


def load_pipeline(config):
    return ShapEImg2ImgPipeline.from_pretrained(
        **config["checkpoint"], torch_dtype=torch.float16
    ).to("cuda")


def reconstruct(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    generate(
        pipe,
        image,
        request["seed"],
        Path(request["output"]),
        sampling,
        device=pipe.device,
    )


if __name__ == "__main__":
    run_cli(load_pipeline, reconstruct, CONFIG, __doc__, prompt_required=False)
