"""Generate images from OpenPose maps with Raulc's FLUX ControlNet on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from src.flux.sampling import get_noise
from torch.nn import functional as F

from tianyi.models.image_to_image import run_cli
from tianyi.models.raulc_flux_openpose.infer import pose_map
from tianyi.models.xlabs_controlnet.model import generate, load_pipeline
from tianyi.platforms.MUXI_C500.flux_1_schnell.infer import T5AttentionProducts
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal

from . import attention, controlnet

CONFIG = Path(__file__).resolve().parents[3] / "models/raulc_flux_openpose/config.json"


def initial_noise(*args, seed, **kwargs):
    # Advance the native generator before matching A100 Box-Muller rounding.
    noise = get_noise(*args, seed=seed, **kwargs)
    values = normal(seed, noise.numel())
    return torch.from_numpy(values).view_as(noise).to(noise)


@torch.autocast("cuda", enabled=False)
def project(layer, x):
    # Each partial T5 projection rounds to BF16 before the next addition.
    total = 0
    original = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        for start in range(0, x.size(-1), 3456):
            channels = slice(start, start + 3456)
            part = F.linear(x[..., channels].float(), layer.weight[:, channels].float())
            total = (total + part).bfloat16().float()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original
    return total.bfloat16()


def load(config):
    pipe = load_pipeline(config, annotator=pose_map)
    # XFlux reads the paths set by load_pipeline at import time.
    from src.flux import xflux_pipeline

    xflux_pipeline.get_noise = initial_noise
    encoder = pipe.t5.encoder.encoder
    first = encoder.block[0].layer[0].SelfAttention
    forward = first.forward

    def attend(*args, **kwargs):
        with T5AttentionProducts():
            return forward(*args, **kwargs)

    first.forward = attend
    for block in encoder.block:
        layer = block.layer[-1].DenseReluDense.wo
        layer.forward = partial(project, layer)
    controlnet.install(pipe.controlnet)
    attention.install(pipe.model)
    return pipe


if __name__ == "__main__":
    run_cli(load, generate, CONFIG, __doc__)
