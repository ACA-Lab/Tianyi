"""Generate Proteus v0.1 images on MetaX C500 with the FP16 KDPM2 pipeline."""

from functools import partial
from pathlib import Path
from unittest.mock import patch
from zlib import decompress

import numpy as np
import torch
from diffusers.pipelines.stable_diffusion_xl import pipeline_stable_diffusion_xl
from diffusers.schedulers import scheduling_k_dpm_2_ancestral_discrete
from diffusers.utils.torch_utils import randn_tensor
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.models.proteus_v0_1 import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


class ScheduleAlphas(torch.Tensor):
    """Apply A100 CPU rounding to the training sigmas in KDPM2.set_timesteps."""

    def __pow__(self, exponent):
        if exponent != 0.5:
            return super().__pow__(exponent)
        values = self.numpy()
        bits = values.view(np.int32)
        # Index the normalized significand and the low bit of the exponent.
        scale = ((bits >> 23) - 127) // 2
        index = bits - (scale << 24) - 0x3F800000
        delta = decompress(Path("/assets/a100-sqrt.bin").read_bytes())
        nearest = np.sqrt(values.astype(np.float64)).astype(np.float32)
        nearest.view(np.int32)[:] += np.frombuffer(delta, np.int8)[index]
        return torch.from_numpy(nearest)


def draw_noise(shape, generator, device, dtype):
    offset = generator.get_offset()
    noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(generator.initial_seed(), noise.numel(), start_offset=offset)
    return noise.copy_(torch.from_numpy(values.astype(np.float16)).view_as(noise))


def project(layer, x):
    bias = layer.bias.float() if layer.bias is not None else None
    with torch.autocast("cuda", enabled=False):
        return F.linear(x.float(), layer.weight.float(), bias).to(x.dtype)


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    scheduler = pipe.scheduler
    scheduler.alphas_cumprod = scheduler.alphas_cumprod.as_subclass(ScheduleAlphas)
    for name, layer in pipe.unet.named_modules():
        if name.endswith("to_out.0"):
            layer.forward = partial(project, layer)
    return pipe


if __name__ == "__main__":
    with (
        patch.object(pipeline_stable_diffusion_xl, "randn_tensor", draw_noise),
        patch.object(scheduling_k_dpm_2_ancestral_discrete, "randn_tensor", draw_noise),
        sdpa_kernel(SDPBackend.MATH),
    ):
        run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
