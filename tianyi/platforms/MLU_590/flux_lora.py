"""Run FLUX.1-dev LoRAs with the MLU590 precision settings."""

from functools import partial
from pathlib import Path

from tianyi.models.flux_lora_fp16 import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux import configure

MODELS = Path(__file__).resolve().parents[2] / "models"


def load_model(config):
    options = {**config, "upcast_vae": True}
    return configure(load_pipeline(options, device="mlu:0", fuse=True))


def run(model, description):
    run_cli(load_model, MODELS / model / "config.json", description)


def run_unfused(model, description):
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        MODELS / model / "config.json",
        description,
        sampling_overrides={
            "generator_device": "cpu",
            "width": 1024,
            "height": 1024,
            "num_inference_steps": 28,
            "max_sequence_length": 512,
        },
    )
