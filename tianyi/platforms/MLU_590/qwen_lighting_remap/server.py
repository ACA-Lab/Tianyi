"""Load the Lighting Remap diffusion model in BF16 on MLU590."""

import os
import runpy
import sys
from functools import wraps
from pathlib import Path

import torch

from tianyi.platforms.MLU_590.precision import set_precision

UNET = (
    "qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_comfyui_4steps_v1.0.safetensors"
)
SCALE_SUFFIX = ".scale_weight"


def dequantize_unet(state):
    for key in sorted(name for name in state if name.endswith(SCALE_SUFFIX)):
        weight_key = key.removesuffix(SCALE_SUFFIX) + ".weight"
        weight = state[weight_key]
        scale = state.pop(key)
        state[weight_key] = weight.to(torch.bfloat16) * scale.to(torch.bfloat16)
    state.pop("scaled_fp8")


def install_loader(utils):
    load = utils.load_torch_file

    @wraps(load)
    def load_weights(ckpt, safe_load=False, device=None, return_metadata=False):
        if Path(ckpt).name != UNET:
            return load(
                ckpt,
                safe_load=safe_load,
                device=device,
                return_metadata=return_metadata,
            )

        state, metadata = load(
            ckpt, safe_load=safe_load, device=torch.device("cpu"), return_metadata=True
        )
        dequantize_unet(state)
        return (state, metadata) if return_metadata else state

    utils.load_torch_file = load_weights


def main():
    root = Path(os.environ["TIANYI_COMFY_ROOT"])
    sys.path.insert(0, str(root))

    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.utils

    set_precision()
    install_loader(comfy.utils)
    runpy.run_path(str(root / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
