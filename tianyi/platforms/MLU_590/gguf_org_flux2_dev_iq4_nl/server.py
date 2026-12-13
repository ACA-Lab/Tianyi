"""Run the FLUX.2 server with native MLU weight transfers."""

import os
import runpy
import sys
from pathlib import Path
from types import ModuleType


def main():
    os.environ.pop("TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT", None)
    # Only skip Comfy Kitchen's CUDA Triton kernels.
    triton = ModuleType("comfy_kitchen.backends.triton")
    triton.__path__ = []
    sys.modules[triton.__name__] = triton

    import torch

    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    torch.backends.cudnn.allow_tf32 = True
    runpy.run_path(
        str(Path(os.environ["TIANYI_COMFY_ROOT"]) / "main.py"), run_name="__main__"
    )


if __name__ == "__main__":
    main()
