"""Generate images with TencentARC's Flux-Mini on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/tencent_flux_mini/config.json"


def load_pipeline(config):
    for module in (
        "deepspeed",
        "xformers",
        "transformer_engine",
        "bitsandbytes",
        "apex",
    ):
        sys.modules[module] = None

    import torch_mlu  # noqa: F401

    from tianyi.models.tencent_flux_mini.infer import load_pipeline as load_flux_mini

    pipe = load_flux_mini(config, device="mlu:0")
    for tokenizer in (pipe.tokenizer, pipe.tokenizer_2):
        length = tokenizer.model_max_length
        if not isinstance(length, int) or length > 1_000_000:
            tokenizer.model_max_length = 1024
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
