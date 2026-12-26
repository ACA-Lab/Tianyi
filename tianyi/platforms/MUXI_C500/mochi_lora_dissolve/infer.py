"""Generate Mochi Dissolve videos on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.mochi_lora_dissolve import infer
from tianyi.models.video_diffusion import run_cli

from .projections import install_projections


def load_pipeline(config):
    # The public mirror has the same BF16 shards as the original Genmo release.
    config["checkpoint"].update(
        repo_id="Xhdyecwig/mochi-1-preview",
        revision="969ac465e6fc593b3f0dd8f4b66ef58a0d49a32a",
    )
    pipe = infer.load_pipeline(config)
    install_projections(pipe)
    return pipe


if __name__ == "__main__":
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"))
