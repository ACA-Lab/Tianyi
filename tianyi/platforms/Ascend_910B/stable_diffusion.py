"""Generate images with Stable Diffusion on Ascend 910B."""

from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_noise, start_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import initial_noise


def main(name, loader=load_pipeline, *, native_cpu=False, draw=initial_noise):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    worker = None

    @torch.inference_mode()
    def generate(pipe, prompt, *, seed, generator_device="cuda", **sampling):
        nonlocal worker
        if generator_device == "cpu":
            if native_cpu:
                return generate_image(
                    pipe, prompt, seed=seed, generator_device="cpu", **sampling
                )
            if worker is None:
                worker = stack.enter_context(start_generator())
            shape = (1, 4, sampling["height"] // 8, sampling["width"] // 8)
            latents = cpu_noise(worker, seed, shape, torch.float16)
        else:
            latents = draw(seed, sampling["height"], sampling["width"])
        return pipe(prompt=prompt, latents=latents.to("npu:0"), **sampling).images[0]

    with ExitStack() as stack:
        run_cli(partial(loader, device="npu:0"), config, __doc__, generate=generate)
