"""Generate images with Qwen-Image HeadshotX on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.qwen_image_lora import build_pipeline
from tianyi.models.text_to_image import run_cli

MODEL = Path(__file__).resolve().parents[3] / "models/qwen_image_headshotx"


def load_pipeline(config):
    return build_pipeline(config).to("mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        MODEL / "config.json",
        __doc__,
        sampling_overrides={
            "num_inference_steps": 50,
            "negative_prompt": None,
            "guidance_scale": 7.5,
        },
    )
