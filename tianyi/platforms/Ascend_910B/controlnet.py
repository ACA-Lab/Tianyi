"""Generate an image from a ControlNet condition and caption."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_controlnet.coco import generate, load_pipeline
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import initial_noise


@torch.inference_mode()
def sample(pipe, request, sampling, condition, *, latents=None):
    if latents is None:
        latents = initial_noise(request["seed"]).to("npu:0")
    image = pipe(
        prompt=request["prompt"], image=condition, latents=latents, **sampling
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def main(name, generate_image=generate):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    run_cli(
        partial(load_pipeline, device="npu:0"),
        partial(generate_image, sample=sample),
        config,
        __doc__,
    )
