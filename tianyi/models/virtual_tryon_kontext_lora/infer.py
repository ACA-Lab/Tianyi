"""Apply the virtual try-on Kontext adapter to the complete source image."""

from pathlib import Path

from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import apply_lora, load_base


def load_pipeline(config):
    pipe = load_base()
    apply_lora(pipe, config["lora"])
    pipe.set_adapters(config["lora"]["adapter_name"], adapter_weights=1.0)
    pipe.to("cuda:0")
    pipe.fuse_lora()
    return pipe, config["prompt_prefix"]


def edit(model, request, sampling):
    pipe, prefix = model
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    prompt = request["prompt"]
    if not prompt:
        prompt = prefix.rstrip()
    elif prompt != prefix.rstrip():
        prompt = prefix + prompt
    request = {**request, "prompt": prompt}
    sampling = {**sampling, "width": image.width, "height": image.height}
    sample_image(pipe, request, sampling, image, generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
