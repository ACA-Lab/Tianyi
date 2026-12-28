"""Generate images with Qwen-Image on Ascend 910B."""

from functools import partial
from pathlib import Path

from diffusers import QwenImagePipeline

from tianyi.models.comfy_video import text_requests
from tianyi.models.qwen_image_lora import create_wuli_pipeline
from tianyi.models.text_to_image import generate_image
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.qwen_edit import StagedConditioning, run_staged


class StagedPipeline(StagedConditioning, QwenImagePipeline):
    pass


def render(pipe, request, sampling):
    image = generate_image(pipe, request["prompt"], seed=request["seed"], **sampling)
    path = Path(request["output"])
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def main(name, loader):
    run_staged(name, loader, render, requests=text_requests(__doc__))


def run_wuli(name):
    with cpu_generator():
        main(name, partial(create_wuli_pipeline, pipeline_class=StagedPipeline))
