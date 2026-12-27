"""Restore an image with InstantIR on Ascend 910B."""

from functools import partial
from itertools import count
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.instantir import infer
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.sdxl import use_clip_activations, use_exact_geglu


def load_pipeline(config):
    pipe = infer.load_pipeline(config, device="npu:0")
    use_clip_activations(pipe)
    use_exact_geglu(pipe.unet)
    use_exact_geglu(pipe.aggregator)
    return pipe


def edit(pipe, request, sampling, *, offsets):
    # The VAE samples without a generator. Only the DDPM stream restarts
    # with each request's seed.
    vae = Philox(42, 1, offset=next(offsets))
    denoiser = Philox(request["seed"], sampling["num_inference_steps"] + 1)
    native = torch.randn

    def randn(*size, **kwargs):
        device = kwargs.get("device")
        if device is None or torch.device(device).type != "npu":
            return native(*size, **kwargs)
        shape = size[0] if len(size) == 1 else size
        stream = vae if kwargs.get("generator") is None else denoiser
        return stream.draw(shape, device=device, dtype=kwargs["dtype"])

    with patch.object(torch, "randn", randn):
        infer.edit(pipe, request, sampling, generator_device="npu:0")


if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    with torch.inference_mode(), fp32_attention():
        run_cli(load_pipeline, partial(edit, offsets=count()), config, __doc__)
