"""Generate Dreamlike Anime 1.0 illustrations on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.dreamlike_anime_1_0 import infer
from tianyi.platforms.MUXI_C500._sd15_projections import use_spatial_projections


def load_pipeline(config):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pipe = infer.load_pipeline(config)
    use_spatial_projections(pipe.unet)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
