"""Generate with FLUX Union Pro 2.0 FP8 and the published Canny image."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.flux_controlnet import (
    generate_with_condition,
    load_controlnet,
    load_pipeline,
)
from tianyi.models.text_to_image import run_cli


def load_components(config, *, offload="sequential", offload_device=None, prepare=None):
    torch.set_num_threads(4)
    source = config["controlnet"]
    path = hf_hub_download(**source, filename=config["condition_file"])
    size = (config["sampling"]["width"], config["sampling"]["height"])
    with Image.open(path) as image:
        condition = image.convert("RGB").resize(size, Image.Resampling.BICUBIC)
    pipe = load_pipeline(
        load_controlnet(source),
        offload=offload,
        offload_device=offload_device,
        prepare=prepare,
    )
    return pipe, condition


if __name__ == "__main__":
    run_cli(
        load_components,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate_with_condition,
    )
