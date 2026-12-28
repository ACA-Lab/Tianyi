"""Generate RGB and 16-bit depth with LDM3D-4C on Ascend 910B."""

import torch

from tianyi.models.ldm3d_4c import infer
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model():
    use_fp32()
    return infer.load_model(device="npu:0")


def generate(pipe, prompt, seed):
    latents = Philox(seed, 1).draw(
        (1, 4, 64, 64), device=pipe.device, dtype=torch.float16
    )
    return infer.generate(pipe, prompt, seed, latents=latents)


if __name__ == "__main__":
    infer.run_cli(__doc__, load_model, generate)
