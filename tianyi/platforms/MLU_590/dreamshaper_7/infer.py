"""Generate images with DreamShaper 7 on MLU590."""

import torch_mlu  # noqa: F401

from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.stable_diffusion import MODELS


def load_pipeline(config):
    files = [
        name.replace(".safetensors", ".fp16.safetensors")
        if name.endswith(".safetensors")
        else name
        for name in config["component_files"]
    ]
    options = {**config["load_options"], "variant": "fp16", "feature_extractor": None}
    config = {**config, "component_files": files, "load_options": options}
    return load_sd_pipeline(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, MODELS / "dreamshaper_7/config.json", __doc__)
