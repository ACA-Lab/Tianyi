"""Keep the Qwen FP8 text encoder weights in FP8 on MLU590."""

import os
import runpy
import sys
from pathlib import Path

import torch

from tianyi.platforms.MLU_590.comfy_fp8 import enable_fp8_casts


def main():
    root = Path(os.environ["TIANYI_COMFY_ROOT"])
    sys.path.insert(0, str(root))

    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.float
    import comfy.model_management

    torch.set_float32_matmul_precision("high")
    torch.backends.mlu.matmul.allow_tf32 = True
    enable_fp8_casts(comfy.model_management, comfy.float)
    runpy.run_path(str(root / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
