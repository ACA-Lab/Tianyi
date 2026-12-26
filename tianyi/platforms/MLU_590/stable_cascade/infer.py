"""Generate images with the Stable Cascade prior and decoder on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/stable_cascade/config.json"


def load_pipeline(config):
    import diffusers_mlu  # noqa: F401

    from tianyi.models.stable_cascade.infer import load_pipeline as load_cascade

    torch.mlu.set_device(0)
    torch.set_num_threads(8)
    set_precision()
    return load_cascade(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
