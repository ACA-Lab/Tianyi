"""Edit with Nunchaku's native INT4 FLUX.1 Kontext."""

import json
from pathlib import Path

from diffusers import FluxKontextPipeline
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files
from tianyi.models.nunchaku_flux_edit import load_flux


def load_pipeline(config, *, device="cuda"):
    manifest = Path(__file__).resolve().parents[1] / "kontext_dev" / "base.json"
    base = json.loads(manifest.read_text())
    base["files"] = {
        name: sha
        for name, sha in base["files"].items()
        if not name.startswith("transformer/")
    }
    return load_flux(
        config["transformer"],
        download_files(**base),
        FluxKontextPipeline,
        device=device,
    )


def edit(pipe, request, sampling, *, generator_device="cuda:0"):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    sample_image(pipe, request, sampling, image, generator_device=generator_device)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
