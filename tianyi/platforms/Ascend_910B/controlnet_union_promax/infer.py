"""Generate four SDXL images per MultiGen depth map on Ascend 910B."""

import torch

from tianyi.models.controlnet_union_promax.infer import generate, main
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.sdxl import use_exact_geglu


def run(pipe, requests, config):
    use_exact_geglu(pipe.unet)
    use_exact_geglu(pipe.controlnet)
    stream = Philox(requests[0]["seed"], len(requests))
    sampling = config["sampling"]
    # All four images share one draw. Advance the counter once per depth map.
    shape = (
        1,
        config["batch_size"],
        4,
        sampling["height"] // 8,
        sampling["width"] // 8,
    )
    latents = (
        stream.draw(shape, device="npu:0", dtype=torch.float16)[0] for _ in requests
    )
    generate(pipe, requests, config, latents=latents)


if __name__ == "__main__":
    use_fp32()
    main(device="npu:0", run=run)
