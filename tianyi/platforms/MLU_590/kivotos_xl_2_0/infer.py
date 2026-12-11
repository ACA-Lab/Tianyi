"""Generate images with Kivotos XL 2.0 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/kivotos_xl_2_0/config.json"


def load_pipeline(config):
    for module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[module] = None

    import torch
    import torch_mlu  # noqa: F401

    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl

    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    return load_sdxl(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
