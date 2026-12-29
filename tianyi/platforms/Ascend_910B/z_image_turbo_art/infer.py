"""Generate images with Z-Image-Turbo-Art on Ascend 910B."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.models.z_image_turbo_art import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    shape = (1, 16, sampling["height"] // 8, sampling["width"] // 8)
    latents = torch.from_numpy(normal_block(seed, shape, 0)).to("npu:0")
    return pipe(prompt=prompt, latents=latents, **sampling).images[0]


if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    run_cli(
        partial(infer.load_pipeline, device="npu:0", threads=4),
        config,
        __doc__,
        generate=generate,
    )
