"""Run UnfilteredAI NSFW-gen on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.text_to_image import run_cli
from tianyi.models.unfilteredai_gen.infer import load_pipeline as load_sdxl


def load_pipeline(config):
    files = [
        name.replace(".fp16.safetensors", ".safetensors")
        for name in config["component_files"]
    ]
    return load_sdxl(
        {**config, "component_files": files},
        device="mlu:0",
        variant=None,
        add_watermarker=False,
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "unfilteredai_gen" / "config.json", __doc__)
