"""Run the shared DDPM sampler with MLU590 precision and random generators."""

import sys

import torch

from tianyi.platforms.MLU_590.precision import set_precision


def run(config):
    sys.modules["transformer_engine"] = None
    sys.modules["xformers"] = None
    from tianyi.models.unconditional_ddpm import run_cli

    set_precision()
    torch.backends.cudnn.allow_tf32 = True
    with torch.inference_mode():
        run_cli(config, device="mlu:0")
