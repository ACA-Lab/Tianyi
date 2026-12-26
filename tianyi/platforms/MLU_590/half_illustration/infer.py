"""Generate images with the Half Illustration LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli


def main():
    for module in ("deepspeed", "xformers", "transformer_engine", "bitsandbytes"):
        sys.modules[module] = None

    import torch_mlu  # noqa: F401

    from tianyi.models.diffusion_lora import load_pipeline

    config = (
        Path(__file__).resolve().parents[3] / "models/half_illustration/config.json"
    )
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        config,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()
