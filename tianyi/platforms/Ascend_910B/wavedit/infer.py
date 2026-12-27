"""Generate WaveDiT Base volumes on one Ascend 910B."""

import os

from tianyi.models.wavedit.infer import main

if __name__ == "__main__":
    os.environ.update(
        K_DIFFUSION_USE_COMPILE="0",
        K_DIFFUSION_USE_FLASH_2="0",
        TORCH_COMPILE_DISABLE="1",
    )
    main(device="npu:0")
