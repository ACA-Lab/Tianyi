"""Start ComfyUI with BF16 VAE decoding and CPU double-precision RoPE."""

import runpy
import sys

import torch

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.argv[0] = str(COMFY / "main.py")
    sys.path.insert(0, str(COMFY))
    sys.modules["triton"] = None
    torch.set_num_threads(4)
    torch.mlu.set_device(0)
    set_precision(convolution_tf32=False)
    torch.backends.cudnn.allow_tf32 = False

    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.model_management as mm

    should_use_bf16 = mm.should_use_bf16
    supports_fp64 = mm.supports_fp64

    def use_bf16(device=None, *args, **kwargs):
        if device is not None and device.type == "mlu":
            return True
        return should_use_bf16(device, *args, **kwargs)

    def use_fp64(device=None):
        if device is not None and device.type == "mlu":
            return False
        return supports_fp64(device)

    mm.should_use_bf16 = use_bf16
    mm.supports_fp64 = use_fp64
    runpy.run_path(sys.argv[0], run_name="__main__")
