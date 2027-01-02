"""Generate images with HassanBlend 1.5.1.2 and the MSE VAE on MetaX C500."""

from functools import partial

import torch

from tianyi.models.hassanblend_1_5_1_2 import infer
from tianyi.platforms.MUXI_C500._sd15_projections import load_tiled_pipeline

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    load_pipeline = partial(load_tiled_pipeline, loader=infer.load_pipeline)
    infer.run_cli(load_pipeline, infer.CONFIG, __doc__)
