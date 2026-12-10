"""Start ComfyUI for Klein 9B with MLU NVFP4 and FP8 weight decoding."""

import runpy
import sys
from types import SimpleNamespace

import torch

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.comfy_nvfp4 import dequantize_nvfp4
from tianyi.platforms.MLU_590.fp8 import widen
from tianyi.platforms.MLU_590.precision import set_precision


def dequantize_fp8(x, scale, output_type=torch.bfloat16):
    return widen(x, output_type) * scale.to(output_type)


def install_fp8_backend():
    from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint
    from comfy_kitchen.registry import registry

    name = "mlu_eager_e4m3_lut"
    output_dtypes = frozenset((torch.float16, torch.bfloat16))
    mlu = frozenset(("mlu",))
    registry.register(
        name=name,
        module=SimpleNamespace(dequantize_per_tensor_fp8=dequantize_fp8),
        capabilities={
            "dequantize_per_tensor_fp8": FunctionConstraints(
                params={
                    "x": ParamConstraint(
                        dtypes=frozenset((torch.float8_e4m3fn,)), devices=mlu
                    ),
                    "scale": ParamConstraint(
                        dtypes=output_dtypes | {torch.float32}, devices=mlu
                    ),
                    "output_type": ParamConstraint(dtypes=output_dtypes),
                },
                default_devices=mlu,
            )
        },
    )
    registry.set_priority([name, *registry._priority])


def main():
    sys.argv[0] = str(COMFY / "main.py")
    sys.path.insert(0, str(COMFY))
    set_precision(convolution_tf32=False)

    import comfy.options

    comfy.options.enable_args_parsing()
    from comfy.quant_ops import TensorCoreNVFP4Layout

    original = TensorCoreNVFP4Layout.dequantize

    def dequantize(cls, packed, params):
        if packed.device.type == "mlu":
            return dequantize_nvfp4(cls, packed, params)
        return original(packed, params)

    TensorCoreNVFP4Layout.dequantize = classmethod(dequantize)
    install_fp8_backend()
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
