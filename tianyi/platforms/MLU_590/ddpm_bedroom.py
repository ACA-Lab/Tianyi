"""Run the 256px LSUN Bedroom DDPMs with one Philox counter per channel."""

import ctypes
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


class BedroomNoise:
    def __init__(self, draw):
        self.draw = draw
        self.generator = None
        self.fill = ctypes.CDLL("/opt/tianyi/bedroom_noise.so").bedroom_noise
        self.fill.argtypes = (ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p)
        self.fill.restype = None

    def __call__(self, shape, *, generator, **kwargs):
        if tuple(shape) != (1, 3, 256, 256):
            raise ValueError("Bedroom DDPM samples one 256 × 256 RGB image at a time")
        if generator is not self.generator:
            self.generator = generator
            self.index = 0

        # Advance the native stream for the initial image and each variance draw.
        native = self.draw(shape, generator=generator, **kwargs)
        noise = torch.empty(shape, dtype=torch.float32, device="cpu")
        self.fill(generator.initial_seed(), self.index, noise.data_ptr())
        self.index += 1
        return noise.to(native)


def run(model):
    prepare_runtime()
    from diffusers.pipelines.ddpm import pipeline_ddpm
    from diffusers.schedulers import scheduling_ddpm

    from tianyi.models.unconditional_ddpm import run_cli

    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    noise = BedroomNoise(pipeline_ddpm.randn_tensor)
    with (
        torch.inference_mode(),
        patch.object(pipeline_ddpm, "randn_tensor", noise),
        patch.object(scheduling_ddpm, "randn_tensor", noise),
    ):
        run_cli(config, device="mlu:0", generator_device="mlu:0")
