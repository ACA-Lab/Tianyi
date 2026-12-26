"""Start the LTX 2.3 ComfyUI server on MLU590."""

import runpy
import sys

import torch

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    sys.argv[0] = str(COMFY / "main.py")
    sys.path.insert(0, str(COMFY))
    torch.set_num_threads(4)
    set_precision()

    import comfy.options

    comfy.options.enable_args_parsing()
    from comfy import model_management

    should_use_bf16 = model_management.should_use_bf16
    synchronize = model_management.synchronize

    def prefer_bf16(device=None, *args, **kwargs):
        target = model_management.get_torch_device() if device is None else device
        if torch.device(target).type == "mlu":
            return True
        return should_use_bf16(device, *args, **kwargs)

    def synchronize_device():
        if model_management.cpu_mode():
            return
        if model_management.get_torch_device().type == "mlu":
            torch.mlu.synchronize()
        else:
            synchronize()

    model_management.should_use_bf16 = prefer_bf16
    model_management.synchronize = synchronize_device
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
