"""Generate images with HassanBlend 1.4 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli


def load_model(config):
    for module in ("transformer_engine", "xformers", "mistral_common", "deepspeed"):
        sys.modules[module] = None

    import torch
    import torch_mlu  # noqa: F401

    from tianyi.models.stable_diffusion import load_pipeline

    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    options = {**config["load_options"], "requires_safety_checker": False}
    return load_pipeline({**config, "load_options": options}, device="mlu:0")


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/hassanblend_1_4/config.json"
    run_cli(
        load_model, config, __doc__, sampling_overrides={"generator_device": "mlu:0"}
    )
