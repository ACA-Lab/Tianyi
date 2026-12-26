"""Generate SD 1.5 images from Kandinsky prior embeddings on Ascend 910B."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.ip_adapter_sd15_text_prior import infer
from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_noise


def generate(pipe, prompt, *, seed, generator_device, **sampling):
    noise = normal_noise(seed, 4 * 64 * 64)
    latents = (
        torch.from_numpy(noise).reshape(1, 4, 64, 64).to("npu:0", dtype=torch.float16)
    )
    return generate_image(
        pipe, prompt, seed=seed, generator_device="cpu", latents=latents, **sampling
    )


if __name__ == "__main__":
    use_fp32()
    load = partial(infer.load_pipeline, device="npu:0")
    run_cli(
        load, Path(infer.__file__).with_name("config.json"), __doc__, generate=generate
    )
