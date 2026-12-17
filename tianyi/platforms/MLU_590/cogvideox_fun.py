"""Animate a reference image with CogVideoX-Fun InP on MLU590."""

import json
import sys
from pathlib import Path

import torch

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.cogvideox_timesteps import set_time_projection
from tianyi.platforms.MLU_590.precision import set_precision


def initial_noise(shape, *, generator, device, dtype):
    from diffusers.utils.torch_utils import randn_tensor

    # Advance the MLU generator once before replacing the draw with A100 noise.
    native = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    noise, _ = normal_noise(generator.initial_seed(), native.numel())
    return torch.from_numpy(noise).reshape(shape).to(dtype).to(device)


def run(model, description, *, resident, frequency_sha256=None):
    requests = read_requests(description, image_conditioned=True)
    set_precision()
    torch.set_num_threads(8)
    # Load Transformers' T5LayerNorm before VideoX-Fun imports the text encoder.
    sys.modules["apex.normalization"] = None
    sys.modules["deepspeed"] = None
    from videox_fun.pipeline import pipeline_cogvideox_fun_inpaint

    from tianyi.models.cogvideox_fun_inpaint import load_pipeline, render

    path = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    config = json.loads(path.read_text())
    pipe = load_pipeline(config, device="mlu:0", resident=resident)
    if frequency_sha256 is not None:
        set_time_projection(pipe.transformer.time_proj, frequency_sha256)
    pipeline_cogvideox_fun_inpaint.randn_tensor = initial_noise
    render(pipe, config, requests, image_conditioned=True, device="mlu:0")
