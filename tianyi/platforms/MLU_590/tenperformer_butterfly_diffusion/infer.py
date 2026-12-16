"""Sample butterflies with tenperformer's 128 × 128 DDPM on MLU590."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tianyi.platforms.MLU_590.a100_noise import load_draw, sine_table
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def main():
    prepare_runtime()
    from diffusers.pipelines.ddpm import pipeline_ddpm
    from diffusers.schedulers import scheduling_ddpm

    from tianyi.models.unconditional_ddpm import run_cli

    torch.set_num_threads(4)
    sine = sine_table()
    fill = load_draw("ddpm128_noise")
    randn = pipeline_ddpm.randn_tensor

    step = 0

    def draw(shape, *, generator, **kwargs):
        nonlocal step
        native = randn(shape, generator=generator, **kwargs)
        if tuple(shape) != (len(generator), 3, 128, 128):
            raise ValueError(f"Unexpected DDPM batch shape {shape}")
        samples = np.empty(shape, dtype=np.float32)
        for gen, sample in zip(generator, samples):
            seed = gen.initial_seed()
            if fill(seed, step, 1, sine.ctypes.data, sample.ctypes.data):
                raise ValueError("DDPM draw outside the A100 sine table")
        step += 1
        return torch.from_numpy(samples).to(native.device)

    def initial(*args, **kwargs):
        nonlocal step
        step = 0
        return draw(*args, **kwargs)

    config = (
        Path(__file__).resolve().parents[3]
        / "models/tenperformer_butterfly_diffusion/config.json"
    )
    with (
        torch.inference_mode(),
        patch.object(pipeline_ddpm, "randn_tensor", initial),
        patch.object(scheduling_ddpm, "randn_tensor", draw),
    ):
        run_cli(config, device="mlu:0")


if __name__ == "__main__":
    main()
