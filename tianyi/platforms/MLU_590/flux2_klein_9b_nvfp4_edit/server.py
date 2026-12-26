"""Start ComfyUI for Klein 9B with MLU NVFP4 and FP8 weight decoding."""

from types import SimpleNamespace

import torch

from tianyi.platforms.MLU_590.comfy_nvfp4_server import main
from tianyi.platforms.MLU_590.fp8 import widen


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


if __name__ == "__main__":
    main(install_fp8_backend)
