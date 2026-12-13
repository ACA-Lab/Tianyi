"""Load Gemma on the host and decode E4M3 weights for the MLU denoiser."""

import runpy
import sys

import torch

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.precision import set_precision


def prepare_weights():
    # Import only the eager backend before ComfyUI probes CUDA Triton.
    triton = sys.modules.get("triton")
    sys.modules["triton"] = None
    try:
        from comfy_kitchen.tensor.fp8 import TensorCoreFP8Layout
    finally:
        if triton is None:
            del sys.modules["triton"]
        else:
            sys.modules["triton"] = triton

    from comfy import model_management

    dequantize = TensorCoreFP8Layout.dequantize.__func__
    initial_device = model_management.text_encoder_initial_device

    def decode(cls, data, params):
        if (
            data.device.type == "mlu"
            and data.dtype == torch.float8_e4m3fn
            and params.orig_dtype == torch.bfloat16
        ):
            # The host cast keeps E4M3 decoding bit-exact. Scale on the device.
            values = data.detach().cpu().to(torch.bfloat16).to(data.device)
            return values * params.scale.to(device=data.device, dtype=torch.bfloat16)
        return dequantize(cls, data, params)

    def stage_encoder(load_device, offload_device, model_size=0):
        if (
            load_device.type == "mlu"
            and offload_device.type == "cpu"
            and model_size > 1024**3
        ):
            return offload_device
        return initial_device(load_device, offload_device, model_size)

    TensorCoreFP8Layout.dequantize = classmethod(decode)
    model_management.text_encoder_initial_device = stage_encoder


if __name__ == "__main__":
    set_precision()
    import comfy.options

    comfy.options.enable_args_parsing()
    prepare_weights()
    runpy.run_path(str(COMFY / "main.py"), run_name="__main__")
