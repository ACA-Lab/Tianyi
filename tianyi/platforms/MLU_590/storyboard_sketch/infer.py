"""Generate storyboard sketches with SDXL on MLU590."""

from functools import wraps
from pathlib import Path

import torch
from torch.overrides import TorchFunctionMode

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590 import sdxl_base_lora


class EulerNoiseScale(TorchFunctionMode):
    def __init__(self, noise):
        self.noise = noise

    def __torch_function__(self, func, types, args=(), kwargs=None):
        # Euler keeps sigma on the CPU. Match CUDA's scalar multiplication
        # without rounding sigma to FP16 before multiplying the noise.
        if func is torch.Tensor.mul and args[1] is self.noise:
            return (args[0] * self.noise.cpu()).to(self.noise.device)
        return func(*args, **(kwargs or {}))


def load_pipeline(config):
    pipe = sdxl_base_lora.load_pipeline(config)
    step = pipe.scheduler.step

    @wraps(step)
    def euler_step(model_output, *args, **kwargs):
        with EulerNoiseScale(model_output):
            return step(model_output, *args, **kwargs)

    pipe.scheduler.step = euler_step
    return sdxl_base_lora.apply_fp16_unet(pipe, native_norm=True)


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/storyboard_sketch/config.json"
    )
    run_cli(load_pipeline, config, __doc__)
