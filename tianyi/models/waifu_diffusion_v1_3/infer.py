"""Generate images with Waifu Diffusion v1.3 on A100 GPUs."""

from pathlib import Path

import numpy as np
import torch
from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from diffusers import PNDMScheduler, StableDiffusionPipeline

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli


class SplitStableDiffusionPipeline(StableDiffusionPipeline):
    @property
    def _execution_device(self):
        return self.unet.device


def load_pipeline(config):
    # Training metadata includes a NumPy float64 scalar.
    with torch.serialization.safe_globals(
        [np.core.multiarray.scalar, np.dtype, type(np.dtype(np.float64))]
    ):
        pipe = load_single_file(config, device="cpu", scheduler_class=PNDMScheduler)
    pipe = SplitStableDiffusionPipeline.from_pipe(pipe)
    pipe.unet.to("cuda:0")
    pipe.vae.to("cuda:0")
    pipe.text_encoder.to("cuda:1")
    add_hook_to_module(
        pipe.text_encoder,
        AlignDevicesHook(execution_device="cuda:1", io_same_device=True),
    )
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
