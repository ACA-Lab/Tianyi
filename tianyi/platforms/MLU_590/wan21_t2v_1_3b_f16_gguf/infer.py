"""Generate Wan2.1-T2V-1.3B clips with the F16 GGUF transformer on MLU590."""

from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.text_to_video_sd import prepare

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/wan21_t2v_1_3b_f16_gguf/config.json"
)


def load_pipeline(config):
    from diffusers.schedulers.scheduling_unipc_multistep_wan21 import (
        UniPCMultistepScheduler,
    )

    from tianyi.models.wan21_t2v_1_3b_f16_gguf.infer import load_pipeline as load_wan

    pipe = load_wan(config)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe


def draw_latents(shape, *, generator, device, dtype):
    from diffusers.utils.torch_utils import randn_tensor

    latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    noise, _ = normal_noise(generator.initial_seed(), latents.numel())
    # The A100 FP32 draw represents both signs of zero as +0.
    noise[noise == 0] = 0.0
    return latents.copy_(torch.from_numpy(noise).reshape(shape))


if __name__ == "__main__":
    prepare()
    from diffusers.pipelines.wan import pipeline_wan

    with patch.object(pipeline_wan, "randn_tensor", draw_latents):
        run_cli(
            load_pipeline,
            CONFIG,
            offload_device="mlu:0",
            generator_device="mlu:0",
        )
