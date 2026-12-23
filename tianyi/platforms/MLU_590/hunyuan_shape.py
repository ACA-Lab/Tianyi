"""Match the initial Hunyuan3D latent and image resize on MLU590."""

import math
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import interpolate
from torchvision.transforms import _functional_tensor

from tianyi.models.hunyuan_shape import ShapeGenerator
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision


def resize(image, *args, **kwargs):
    if (
        image.device.type == "mlu"
        and kwargs.get("mode") == "bilinear"
        and kwargs.get("antialias")
    ):
        return interpolate(image.cpu(), *args, **kwargs).to(image.device)
    return interpolate(image, *args, **kwargs)


def load_shape(pipeline_type, model):
    class Pipeline(pipeline_type):
        def prepare_latents(self, batch_size, dtype, device, generator, latents=None):
            if latents is None and generator is None:
                shape = (batch_size, *self.vae.latent_shape)
                # Advance the device generator once, then use the A100 thread layout.
                torch.randn(shape, device=device, dtype=dtype)
                noise = normal_noise(torch.initial_seed(), 0, math.prod(shape))
                latents = torch.from_numpy(noise.reshape(shape)).to(device, dtype)
            return super().prepare_latents(
                batch_size, dtype, device, generator, latents
            )

    set_precision()
    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    return MLUShape(Pipeline, config)


class MLUShape(ShapeGenerator):
    def save_mesh(self, inputs, output, **kwargs):
        with patch.object(_functional_tensor, "interpolate", resize):
            super().save_mesh(inputs, output, **kwargs)
