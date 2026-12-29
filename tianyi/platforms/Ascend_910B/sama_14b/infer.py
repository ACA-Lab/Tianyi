"""Edit a video with SAMA-14B on Ascend 910B."""

import os

from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    os.environ["VIDEOX_ATTENTION_TYPE"] = "SDPA"
    os.environ["XFORMERS_DISABLED"] = "1"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    use_fp32()

    from tianyi.models.sama_14b.infer import main

    main(device="npu:0")
