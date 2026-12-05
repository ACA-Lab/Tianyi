"""Run FlashSDXL on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.flash_sdxl.infer import load_pipeline as load_flash
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    checkpoint = {
        **config["checkpoint"],
        "revision": "462165984030d82259a11f4367a4eed129e94a7b",
    }
    files = [
        name.replace(".safetensors", ".fp16.safetensors")
        for name in config["component_files"]
    ]
    options = {**config["load_options"], "variant": "fp16", "add_watermarker": False}
    return load_flash(
        {
            **config,
            "checkpoint": checkpoint,
            "component_files": files,
            "load_options": options,
        },
        device="mlu:0",
        fuse=True,
        upcast_vae=False,
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "flash_sdxl" / "config.json", __doc__)
