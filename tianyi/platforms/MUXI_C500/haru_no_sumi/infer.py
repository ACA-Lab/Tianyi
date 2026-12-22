"""Generate Haru no Sumi illustrations on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import PNDMScheduler
from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion
from torch.nn import functional as F

from tianyi.models.haru_no_sumi import infer
from tianyi.platforms.MUXI_C500.alt_diffusion_m9.infer import draw_noise
from tianyi.platforms.MUXI_C500.kipaki_egyptian_scifi.infer import (
    conv3x3,
    layer_norm,
    spatial_layers,
)
from tianyi.platforms.MUXI_C500.van_gogh_diffusion.infer import attention, group_norm


def spatial_conv(layer, x):
    return conv3x3(layer, x).contiguous(memory_format=torch.channels_last)


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    pipe = infer.load_pipeline(config)
    # The A100 run used PNDM. The single-file loader can default to DDIM.
    pipe.scheduler = PNDMScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        skip_prk_steps=True,
        steps_offset=1,
    )
    for module in pipe.text_encoder.modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.forward = partial(layer_norm, module)
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            eps = torch.tensor(layer.eps, dtype=torch.float16).item()
            layer.forward = partial(group_norm, layer, eps)
    for layer in spatial_layers(pipe.unet):
        layer.forward = partial(spatial_conv, layer)
    return pipe


if __name__ == "__main__":
    with (
        patch.object(pipeline_stable_diffusion, "randn_tensor", draw_noise),
        patch.object(F, "scaled_dot_product_attention", attention),
    ):
        infer.run_cli(
            load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
        )
