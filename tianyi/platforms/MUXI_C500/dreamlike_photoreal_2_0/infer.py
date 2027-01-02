"""Generate photographs with Dreamlike Photoreal 2.0 on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.dreamlike_photoreal_2_0 import infer
from tianyi.platforms.MUXI_C500._sd15_projections import use_spatial_projections


def load_pipeline(config):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pipe = infer.load_pipeline(config)
    use_spatial_projections(pipe.unet)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
