"""Generate images with Hyper-SD's 8-step SDXL LoRA on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401
from diffusers import EulerDiscreteScheduler

from tianyi.models.sdxl_lora import load_pipeline as load_sdxl_lora
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = load_sdxl_lora(config, device="mlu:0", add_watermarker=False)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/hyper_sdxl_8step_cfg/config.json"
    )
    run_cli(
        load_pipeline,
        config,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
