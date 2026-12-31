"""Generate an image from a control map and caption with SDXL ControlNet."""

from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

from diffusers import EulerAncestralDiscreteScheduler
from diffusers.schedulers import scheduling_euler_ancestral_discrete

from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_controlnet import generate_from_map, load_dpm_pipeline
from tianyi.platforms.Ascend_910B.controlnet import sample
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.sdxl import use_exact_geglu


def load_pipeline(config, *, loader):
    pipe = loader(config, device="npu:0")
    use_exact_geglu(pipe.unet)
    use_exact_geglu(pipe.controlnet)
    return pipe


def generate(pipe, request, sampling, *, generate_image=generate_from_map):
    shape = (1, 4, sampling["height"] // 8, sampling["width"] // 8)
    ancestral = isinstance(pipe.scheduler, EulerAncestralDiscreteScheduler)
    steps = sampling["num_inference_steps"] if ancestral else 0
    stream = Philox(request["seed"], 1 + steps)
    latents = stream.draw(shape, device="npu:0", dtype=pipe.unet.dtype)
    noise = (
        patch.object(scheduling_euler_ancestral_discrete, "randn_tensor", stream.draw)
        if ancestral
        else nullcontext()
    )
    with noise:
        generate_image(pipe, request, sampling, sample=partial(sample, latents=latents))


def main(name, loader=load_dpm_pipeline, *, generate_image=generate_from_map):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    run_cli(
        partial(load_pipeline, loader=loader),
        partial(generate, generate_image=generate_image),
        config,
        __doc__,
    )


def run_with_cpu_noise(model, loader, generate_image):
    use_fp32()
    with cpu_generator():
        run_cli(
            partial(loader, device="npu:0"),
            generate_image,
            Path(model.__file__).with_name("config.json"),
            model.__doc__,
        )
