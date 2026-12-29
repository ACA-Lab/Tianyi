"""Generate images with mrfakename's Z-Image-Turbo on Ascend 910B."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.mrfakename_z_image_turbo import infer
from tianyi.models.text_to_image import run_cli
from tianyi.models.z_image_checkpoint import load_pipeline
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    latents = sfu_noise(
        (1, 16, sampling["height"] // 8, sampling["width"] // 8),
        generator=torch.Generator().manual_seed(seed),
        device="npu:0",
        dtype=torch.float32,
    )
    return pipe(prompt=prompt, latents=latents, **sampling).images[0]


if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    config = Path(infer.__file__).with_name("config.json")
    load = partial(load_pipeline, offload_device="npu")
    run_cli(load, config, __doc__, generate=generate)
