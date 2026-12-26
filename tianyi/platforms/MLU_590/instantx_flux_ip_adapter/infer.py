"""Generate images from a prompt and a style reference on MLU590."""

from pathlib import Path

import pipeline_flux_ipa
import torch
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.image_to_image import run_cli
from tianyi.models.instantx_flux_ip_adapter import infer
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

from .attention import install_attention
from .projections import install_projections


def initial_noise(shape, *, generator, device, dtype):
    # Advance the device generator exactly once, as in the upstream pipeline.
    native = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values, _ = normal_noise(
        generator.initial_seed(), native.numel(), positive_radius=True
    )
    return torch.from_numpy(values).view(shape).to(dtype).to(device)


def load_pipeline(config):
    set_precision()
    adapter, reference = infer.load_pipeline(config, device="mlu:0")
    pipeline_flux_ipa.randn_tensor = initial_noise
    install_attention(adapter)
    install_projections(adapter)
    return adapter, reference


if __name__ == "__main__":
    generate = torch.inference_mode()(infer.generate)
    run_cli(
        load_pipeline, generate, Path(infer.__file__).with_name("config.json"), __doc__
    )
