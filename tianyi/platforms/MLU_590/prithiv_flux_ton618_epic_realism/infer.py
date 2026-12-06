"""Run Ton618 Epic Realism LoRA on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.flux_lora_fp16 import load_pipeline as load_flux
from tianyi.models.text_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/prithiv_flux_ton618_epic_realism/config.json"
)


def load_pipeline(config):
    return load_flux({"lora": config["lora"]}, device="mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline, CONFIG, __doc__, sampling_overrides={"negative_prompt": None}
    )
