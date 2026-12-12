"""Run Wan workflows with TF32 disabled in the ComfyUI process."""

import importlib
import os
import runpy

import comfy.options

from tianyi.models.comfy_video import COMFY

if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
    # ComfyUI chooses the CUDA allocator before PyTorch reads its settings.
    comfy.options.enable_args_parsing()
    importlib.import_module("cuda_malloc")
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runpy.run_path(str(COMFY / "main.py"), run_name="__main__")
