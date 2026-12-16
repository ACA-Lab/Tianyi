"""Sample 128 × 128 aurora images with the FP32 DDPM on MLU590."""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_pair
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def draw(shape, *, generator, device, dtype, **kwargs):
    # Each DDPM draw consumes one Philox block per pixel channel. Keep both
    # scaling operations in FP32 before adding the half-unit offsets.
    counter = generator.get_offset()
    x, y = philox_pair(generator.initial_seed(), counter // 4, math.prod(shape))
    generator.set_offset(counter + 4)
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    radius = np.sqrt(-2 * np.log(x.astype(np.float32) * scale + scale / 2))
    angle = y.astype(np.float32) * turn + turn / 2
    return torch.from_numpy(radius * np.sin(angle)).reshape(shape).to(device, dtype)


def main():
    prepare_runtime()
    from diffusers.pipelines.ddpm import pipeline_ddpm
    from diffusers.schedulers import scheduling_ddpm

    from tianyi.models.unconditional_ddpm import run_cli

    config = Path(__file__).resolve().parents[3] / "models/sd_aurora_128/config.json"
    with (
        torch.inference_mode(),
        patch.object(pipeline_ddpm, "randn_tensor", draw),
        patch.object(scheduling_ddpm, "randn_tensor", draw),
    ):
        run_cli(config, device="mlu:0", generator_device="mlu:0")


if __name__ == "__main__":
    main()
