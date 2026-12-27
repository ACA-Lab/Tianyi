"""Run DeepGen image editing on one Ascend 910B."""

from pathlib import Path

import deepgen_pipeline
import torch

from tianyi.models.deepgen_image_edit import infer
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32


def noise(shape, *, generator, device, dtype):
    return Philox(generator.initial_seed(), 1).draw(shape, device=device, dtype=dtype)


def load_pipeline(config):
    use_fp32()
    pipe = infer.load_pipeline(config, device="npu:0")
    # Only the initial latent uses Philox. The VAE keeps its NPU stream.
    deepgen_pipeline.randn_tensor = noise
    torch.npu.manual_seed(42)
    return pipe


if __name__ == "__main__":
    infer.run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
