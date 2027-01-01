"""Generate images with Waifu Diffusion v1.3 on A100 GPUs."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from diffusers import PNDMScheduler, StableDiffusionPipeline

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli

CHECKPOINT_SHA256 = "4afab9126057859b34d13d6207d90221d0b017b7580469ea70cee37757a29edd"


class SplitStableDiffusionPipeline(StableDiffusionPipeline):
    @property
    def _execution_device(self):
        return self.unet.device


def _load_checkpoint(checkpoint, **kwargs):
    digest = hashlib.sha256()
    with open(checkpoint, "rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError(f"Unexpected Waifu Diffusion v1.3 checkpoint: {checkpoint}")

    # Training metadata in this checkpoint includes a NumPy float64 scalar.
    with torch.serialization.safe_globals(
        [np.core.multiarray.scalar, np.dtype, type(np.dtype(np.float64))]
    ):
        return StableDiffusionPipeline.from_single_file(checkpoint, **kwargs)


def load_pipeline(config):
    pipe = load_single_file(
        config,
        device="cpu",
        scheduler_class=PNDMScheduler,
        checkpoint_loader=_load_checkpoint,
    )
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
