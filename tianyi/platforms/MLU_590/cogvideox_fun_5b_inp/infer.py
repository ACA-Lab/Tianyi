"""Animate a reference image with CogVideoX-Fun 5B InP on MLU590."""

import json
import sys
from pathlib import Path

import torch
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.cogvideox_timesteps import set_time_projection
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/cogvideox_fun_5b_inp/config.json"
FREQUENCY_SHA256 = "45f76118a95820aae8c2470af111d0af1daa8cc6a3bd736ee6b67a80a561d997"


def initial_noise(shape, *, generator, device, dtype):
    # Advance the MLU generator once before replacing the draw with A100 noise.
    native = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    noise, _ = normal_noise(generator.initial_seed(), native.numel())
    return torch.from_numpy(noise).reshape(shape).to(dtype).to(device)


if __name__ == "__main__":
    requests = read_requests(__doc__, image_conditioned=True)
    set_precision()
    torch.set_num_threads(8)
    # Load Transformers' T5LayerNorm before VideoX-Fun imports the text encoder.
    sys.modules["apex.normalization"] = None
    sys.modules["deepspeed"] = None
    from videox_fun.pipeline import pipeline_cogvideox_fun_inpaint

    from tianyi.models.cogvideox_fun_inpaint import load_pipeline, render

    config = json.loads(CONFIG.read_text())
    pipe = load_pipeline(config, device="mlu:0", resident=True)
    set_time_projection(pipe.transformer.time_proj, FREQUENCY_SHA256)
    pipeline_cogvideox_fun_inpaint.randn_tensor = initial_noise
    render(pipe, config, requests, image_conditioned=True, device="mlu:0")
