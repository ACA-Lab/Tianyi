"""Predict camera poses and point maps with Pi3X on Ascend 910B."""

import os

from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    os.environ["XFORMERS_DISABLED"] = "1"
    from tianyi.models.pi3x.infer import main

    use_fp32()
    main(device="npu:0")
