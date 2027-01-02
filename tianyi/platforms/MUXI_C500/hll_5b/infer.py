"""Generate HLL-5b images on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.hll_5b import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._sd15_projections import use_fixed_projections


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pipe = infer.load_pipeline(config)
    use_fixed_projections(pipe.unet)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
