"""Edit RGB images with Runware's Qwen Image Edit snapshot on MLU590."""

from pathlib import Path

import torch
from diffusers import QwenImageEditPipeline
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_encoder import load_encoder
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    repo = config["repo_id"]
    revision = config["revision"]
    encoder = load_encoder(repo, subfolder="text_encoder", revision=revision)
    pipe = QwenImageEditPipeline.from_pretrained(
        repo, revision=revision, torch_dtype=torch.bfloat16, text_encoder=encoder
    )
    return pipe.to("mlu:0")


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    sample_image(pipe, request, sampling, image, generator_device="mlu")


if __name__ == "__main__":
    torch.set_num_threads(4)
    set_precision()
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_pipeline, edit, models / "runware_qwen_image_edit/config.json", __doc__
    )
