"""Generate images with AI Picasso's Emi model on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/emi/config.json"


def load_pipeline(config):
    return load_sdxl(
        {
            **config,
            "torch_dtype": "float16",
            "cpu_threads": None,
            "load_options": {"use_safetensors": True},
            "scheduler": {
                "class": "EulerDiscreteScheduler",
                "settings": config["scheduler"],
            },
        },
        device="mlu:0",
    )


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
