"""Generate images with Stable Diffusion on Ascend 910B."""

import os
import subprocess
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import initial_noise


def cpu_noise(worker, seed):
    worker.stdin.write(f"{seed}\n".encode())
    worker.stdin.flush()
    data = worker.stdout.read(4 * 64 * 64 * 2)
    if len(data) != 4 * 64 * 64 * 2:
        raise RuntimeError("Incomplete latent from the PyTorch 2.6 CPU generator")
    return torch.frombuffer(bytearray(data), dtype=torch.float16).reshape(1, 4, 64, 64)


def start_generator():
    # PyTorch 2.12 and 2.6 produce different FP16 samples for the same CPU seed.
    return subprocess.Popen(
        [sys.executable, Path(__file__).with_name("cpu_noise.py")],
        env={
            **os.environ,
            "PYTHONPATH": "/opt/cpu26:/opt/sd15",
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        },
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )


def main(name, loader=load_pipeline):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    worker = None

    @torch.inference_mode()
    def generate(pipe, prompt, *, seed, generator_device="cuda", **sampling):
        nonlocal worker
        if generator_device == "cpu":
            if worker is None:
                worker = stack.enter_context(start_generator())
            latents = cpu_noise(worker, seed)
        else:
            latents = initial_noise(seed, sampling["height"], sampling["width"])
        return pipe(prompt=prompt, latents=latents.to("npu:0"), **sampling).images[0]

    with ExitStack() as stack:
        run_cli(partial(loader, device="npu:0"), config, __doc__, generate=generate)
