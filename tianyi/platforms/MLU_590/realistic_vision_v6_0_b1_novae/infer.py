"""Generate images with Realistic Vision V6.0 B1 noVAE on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/realistic_vision_v6_0_b1_novae/config.json"
)


def load_pipeline(config):
    for module in ("deepspeed", "xformers", "transformer_engine", "mistral_common"):
        sys.modules[module] = None

    import torch_mlu  # noqa: F401

    from tianyi.models.realistic_vision import load_pipeline as load_realistic_vision

    return load_realistic_vision(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
