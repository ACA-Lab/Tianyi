"""Generate images with Union Pro 2.0 and its released Canny condition."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

from tianyi.models.flux_controlnet import load_controlnet, load_pipeline
from tianyi.models.text_to_image import run_cli


def load_components(config):
    torch.set_num_threads(4)
    source = config["controlnet"]
    path = hf_hub_download(**source, filename=config["condition_file"])
    size = (config["sampling"]["width"], config["sampling"]["height"])
    with Image.open(path) as image:
        condition = ImageOps.fit(image.convert("RGB"), size, Image.Resampling.LANCZOS)
    return load_pipeline(load_controlnet(source)), condition


@torch.inference_mode()
def generate(components, prompt, *, seed, **sampling):
    pipe, condition = components
    return (
        pipe(
            prompt=prompt,
            control_image=condition,
            generator=torch.Generator("cuda:0").manual_seed(seed),
            **sampling,
        )
        .images[0]
        .convert("RGB")
    )


if __name__ == "__main__":
    run_cli(
        load_components,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
