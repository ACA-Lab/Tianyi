"""Start the LingBot ComfyUI server on MLU590."""

import importlib
import runpy
import sys

import torch_mlu  # noqa: F401

from tianyi.models.comfy_video import COMFY

if __name__ == "__main__":
    sys.modules["transformer_engine"] = None
    # The dense checkpoint uses the eager kernels in Comfy Kitchen.
    triton = sys.modules.get("triton")
    sys.modules["triton"] = None
    try:
        importlib.import_module("comfy_kitchen")
    finally:
        if triton is None:
            sys.modules.pop("triton")
        else:
            sys.modules["triton"] = triton
    sys.path.insert(0, str(COMFY))
    sys.argv[0] = str(COMFY / "main.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
