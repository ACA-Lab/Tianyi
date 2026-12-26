"""Run an SD 1.5 single-file checkpoint with its original CLIP and scheduler."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli


def run(model, description, *, scheduler):
    for module in (
        "deepspeed",
        "xformers",
        "transformer_engine",
        "bitsandbytes",
        "apex",
    ):
        sys.modules[module] = None

    import diffusers
    import torch
    import torch_mlu  # noqa: F401

    from tianyi.models.stable_diffusion import load_single_file

    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    run_cli(
        partial(
            load_single_file,
            scheduler_class=getattr(diffusers, scheduler),
            device="mlu:0",
        ),
        config,
        description,
        sampling_overrides={"generator_device": "mlu:0"},
    )
