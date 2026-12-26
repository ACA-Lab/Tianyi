"""Configure MLU attention before ComfyUI loads the JoyAI-Echo nodes."""

import runpy

import torch

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    torch.backends.mlu.allow_fp16_bf16_reduction_math_sdp(True)
    runpy.run_path(str(COMFY / "main.py"), run_name="__main__")
