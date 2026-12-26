"""Generate images with the Paul Cézanne FLUX LoRA on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli


def load_model(config):
    for module in (
        "deepspeed",
        "xformers",
        "transformer_engine",
        "bitsandbytes",
        "apex",
    ):
        sys.modules[module] = None

    import torch
    import torch_mlu  # noqa: F401

    from tianyi.models.diffusion_lora import load_pipeline

    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    return load_pipeline(config, device="mlu:0")


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/openfree_flux_paul_cezanne/config.json"
    )
    run_cli(
        load_model, config, __doc__, sampling_overrides={"generator_device": "mlu:0"}
    )
