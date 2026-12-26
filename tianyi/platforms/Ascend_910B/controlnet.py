"""Generate an image from an SD 1.5 ControlNet condition and caption."""

from functools import partial
from pathlib import Path

import numpy as np
import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_controlnet.coco import generate, load_pipeline
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import philox_pair


def initial_noise(seed):
    # SD 1.5 rounds the uniform draws to FP32 before the Box-Muller transform.
    x, y = philox_pair(seed, 4 * 64 * 64)
    u = (x + np.float32(0.5)) * np.float32(2**-32)
    angle = (y + np.float32(0.5)) * np.float32(2 * np.pi * 2**-32)
    noise = np.sqrt(-2 * np.log(u)) * np.sin(angle)
    return torch.from_numpy(noise.astype(np.float16)).reshape(1, 4, 64, 64)


@torch.inference_mode()
def sample(pipe, request, sampling, condition):
    latents = initial_noise(request["seed"]).to("npu:0")
    image = pipe(
        prompt=request["prompt"], image=condition, latents=latents, **sampling
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def main(name):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    run_cli(
        partial(load_pipeline, device="npu:0"),
        partial(generate, sample=sample),
        config,
        __doc__,
    )
