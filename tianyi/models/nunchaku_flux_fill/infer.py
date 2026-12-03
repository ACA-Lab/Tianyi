"""Edit with Nunchaku's native INT4 FLUX.1 Fill."""

from pathlib import Path

from diffusers import FluxFillPipeline
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.nunchaku_flux_edit import load_flux


def load_pipeline(config):
    base = snapshot_download(
        **config["base"],
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "text_encoder*/*",
            "tokenizer*/*",
            "vae/*",
        ],
    )
    return load_flux(config["transformer"], base, FluxFillPipeline)


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    mask = Image.new("L", image.size, 255)
    sample_image(pipe, request, {**sampling, "mask_image": mask}, image)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
