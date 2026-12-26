"""Generate PixArt images using the configured resolution bucket."""

from contextlib import ExitStack
from functools import partial
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.schedulers import scheduling_lcm

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_noise, start_generator
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32


def main(name, loader):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    worker = None

    @torch.inference_mode()
    def generate(pipe, prompt, *, seed, generator_device, **sampling):
        nonlocal worker
        if generator_device == "cpu":
            if worker is None:
                worker = stack.enter_context(start_generator())
            generator = torch.Generator("cpu").manual_seed(seed)

            def draw(shape, *, device, dtype, **kwargs):
                nonlocal seed
                noise = cpu_noise(worker, seed, shape, dtype)
                seed = None
                return noise.to(device)
        else:
            generator = None
            draw = Philox(seed, 1).draw

        module = import_module(type(pipe).__module__)
        with (
            patch.object(module, "randn_tensor", draw),
            patch.object(scheduling_lcm, "randn_tensor", draw),
        ):
            return pipe(prompt=prompt, generator=generator, **sampling).images[0]

    with ExitStack() as stack:
        run_cli(partial(loader, device="npu:0"), config, __doc__, generate=generate)
