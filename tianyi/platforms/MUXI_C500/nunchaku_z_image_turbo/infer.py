"""Generate images with the Nunchaku INT4 R128 Z-Image-Turbo model on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from diffusers.utils import import_utils

from tianyi.models.text_to_image import run_cli


def request_inputs(request):
    if "initial_noise" not in request:
        return {}
    noise = torch.load(request["initial_noise"], map_location="cpu", weights_only=True)
    if noise.dtype != torch.float32:
        raise ValueError("Z-Image requires FP32 initial noise")
    return {"latents": noise}


if __name__ == "__main__":
    import_utils._flash_attn_available = False

    from tianyi.models.nunchaku_z_image_turbo import infer
    from tianyi.platforms.MUXI_C500.nunchaku_z_image_turbo.transformer import (
        load_transformer,
    )

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    run_cli(
        partial(infer.load_pipeline, load_transformer=load_transformer),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        request_inputs=request_inputs,
    )
