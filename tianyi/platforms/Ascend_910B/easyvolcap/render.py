"""Route EasyVolcap's CUDA calls to the NPU before it builds the renderer."""

import os

from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    from torch_npu.contrib import transfer_to_npu  # noqa: F401

    use_fp32()
    from tianyi.models.easyvolcap._render import main

    main()
