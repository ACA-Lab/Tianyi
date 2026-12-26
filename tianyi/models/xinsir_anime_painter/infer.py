"""Generate images with Anime Painter using a scribble map and caption."""

from pathlib import Path

from diffusers import EulerDiscreteScheduler
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files
from tianyi.models.sdxl_controlnet import load_pipeline


def load_anime_painter(config, *, device="cuda:0", upcast_vae=True):
    base = download_files(**config["base"])
    pipeline_config = {
        "base": {"pretrained_model_name_or_path": base, "variant": "fp16"},
        "controlnet": config["controlnet"],
    }
    pipe = load_pipeline(pipeline_config, device=device, upcast_vae=upcast_vae)
    pipe.scheduler = EulerDiscreteScheduler.from_config(config["scheduler"])
    return pipe


def generate(pipe, request, sampling):
    size = (sampling["width"], sampling["height"])
    if "image" in request:
        with Image.open(request["image"]) as control:
            image = control.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    else:
        # Caption-only GenEval supplies a neutral control map for every prompt.
        image = Image.new("RGB", size, (127, 127, 127))
    sample_image(pipe, request, sampling, image, generator_device="cpu")


if __name__ == "__main__":
    run_cli(
        load_anime_painter, generate, Path(__file__).with_name("config.json"), __doc__
    )
