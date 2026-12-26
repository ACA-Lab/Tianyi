"""Run FLUX.1-dev LoRAs with the A100 loading and sampling settings."""

from pathlib import Path

from tianyi.models.flux_lora_fp16 import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux import configure

MODELS = Path(__file__).resolve().parents[2] / "models"


def load_model(config):
    return configure(load_pipeline(config, device="mlu:0"))


def run(model, description):
    run_cli(load_model, MODELS / model / "config.json", description)
