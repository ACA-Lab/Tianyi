"""Edit an RGB image with the native Step1X-Edit i1258 generator."""

from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from inference import ImageGenerator
from PIL import Image

from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    weights = Path(
        snapshot_download(
            **config["model"],
            allow_patterns=["step1x-edit-i1258.safetensors", "vae.safetensors"],
        )
    )
    encoder = snapshot_download(
        **config["text_encoder"], allow_patterns=["*.json", "*.txt", "*.safetensors"]
    )
    return ImageGenerator(
        ae_path=str(weights / "vae.safetensors"),
        dit_path=str(weights / "step1x-edit-i1258.safetensors"),
        qwen2vl_model_path=encoder,
        device=device,
        **config["pipeline"],
    )


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        reference = source.convert("RGB")
    image = pipe.generate_image(
        request["prompt"], ref_images=reference, seed=request["seed"], **sampling
    )[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
