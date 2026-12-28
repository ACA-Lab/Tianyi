"""Generate images with Nunchaku's INT4 SDXL UNet on Ascend 910B."""

from unittest.mock import patch

import torch
from nunchaku.models.unets import unet_sdxl

from tianyi.models.nunchaku_sdxl.infer import load_pipeline
from tianyi.platforms.Ascend_910B.nunchaku_qwen_image_edit.int4 import (
    prepare_transformer,
)
from tianyi.platforms.Ascend_910B.sdxl import main


def load_sdxl(config, device):
    # Nunchaku normally chooses the weight format from the CUDA compute capability.
    with patch.object(unet_sdxl, "get_precision", return_value="int4"):
        pipe = load_pipeline(config, device="cpu")
    prepare_transformer(pipe.unet)
    return pipe.to(device)


if __name__ == "__main__":
    main("nunchaku_sdxl", load_sdxl, latent_dtype=torch.bfloat16, draws_per_step=1)
