"""Start ComfyUI with the eager FP4 decoder."""

import os
import runpy
import sys

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision(convolution_tf32=os.getenv("TIANYI_MLU_LTX_CNNL_TF32", "1") == "1")
    sys.modules["deepspeed"] = None
    sys.modules["triton"] = None
    import comfy_kitchen

    if "dequantize_nvfp4" not in comfy_kitchen.list_backends()["eager"]["capabilities"]:
        raise RuntimeError("Gemma needs the eager NVFP4 decoder")
    runpy.run_path(str(COMFY / "main.py"), run_name="__main__")
