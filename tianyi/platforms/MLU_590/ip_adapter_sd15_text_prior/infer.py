"""Run SD1.5 IP-Adapter with the Kandinsky prior on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.stable_diffusion import generate


def load_pipeline(config):
    from tianyi.models.ip_adapter_sd15_text_prior.infer import (
        load_pipeline as load_adapter,
    )

    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    return load_adapter(config, device="mlu:0")


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    config = models / "ip_adapter_sd15_text_prior" / "config.json"
    run_cli(load_pipeline, config, __doc__, generate=generate)
