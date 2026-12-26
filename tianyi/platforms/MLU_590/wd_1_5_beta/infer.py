"""Run Waifu Diffusion 1.5 Beta on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.stable_diffusion import generate


def load_pipeline(config):
    from tianyi.models.wd_1_5_beta.infer import load_pipeline as load_waifu_pipeline

    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    return load_waifu_pipeline(config, device="mlu:0")


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_pipeline,
        models / "wd_1_5_beta" / "config.json",
        __doc__,
        generate=generate,
    )
