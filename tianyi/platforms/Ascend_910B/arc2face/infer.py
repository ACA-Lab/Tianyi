"""Generate an Arc2Face portrait on Ascend 910B."""

import torch

from tianyi.models.arc2face.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import draw_noise


def latents(seed):
    return draw_noise(
        (1, 4, 64, 64),
        generator=torch.Generator().manual_seed(seed),
        device="npu:0",
        dtype=torch.float16,
    )


if __name__ == "__main__":
    use_fp32()
    main(device="npu:0", noise=latents, cpu_detector=True)
