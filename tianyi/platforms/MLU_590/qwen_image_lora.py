"""Run the shared Qwen-Image LoRA recipe on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.qwen_image_lora import build_pipeline
from tianyi.models.text_to_image import run_cli

MODELS = Path(__file__).resolve().parents[2] / "models"


def load_pipeline(config):
    return build_pipeline(config).to("mlu:0")


def run(model, description):
    run_cli(
        load_pipeline,
        MODELS / model / "config.json",
        description,
        sampling_overrides={
            "num_inference_steps": 50,
            "negative_prompt": None,
            "guidance_scale": 7.5,
        },
    )
