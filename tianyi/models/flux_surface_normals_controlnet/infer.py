"""Generate images with FLUX.1-dev and a surface-normal map."""

from pathlib import Path

from PIL import Image

from tianyi.models.flux_controlnet import (
    generate_with_condition,
    load_controlnet,
    load_pipeline,
)
from tianyi.models.image_to_image import run_cli


def load_normals_pipeline(config, *, offload_device=None):
    return load_pipeline(
        load_controlnet(config["controlnet"]), offload_device=offload_device
    )


def generate(pipe, request, sampling, *, device="cuda:0"):
    with Image.open(request["image"]) as source:
        condition = source.convert("RGB")
    image = generate_with_condition(
        (pipe, condition),
        request["prompt"],
        seed=request["seed"],
        device=device,
        **sampling,
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


if __name__ == "__main__":
    run_cli(
        load_normals_pipeline,
        generate,
        Path(__file__).with_name("config.json"),
        __doc__,
    )
