"""Generate Mochi Dissolve videos on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.mochi_lora_dissolve import infer
from tianyi.models.video_diffusion import run_cli

from .projections import install_projections


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    install_projections(pipe)
    return pipe


if __name__ == "__main__":
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"))
