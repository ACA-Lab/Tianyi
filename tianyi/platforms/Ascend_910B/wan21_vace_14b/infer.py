"""Offload the INT8 VACE transformer between CPU and NPU."""

import torch
from torchao.dtypes.affine_quantized_tensor import AffineQuantizedTensor

from tianyi.models.wan21_vace_14b.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32


# TorchAO 0.15 checks both tensor class and shape during Module.to().
@AffineQuantizedTensor.implements_torch_function(
    torch._has_compatible_shallow_copy_type
)
def compatible_weights(func, types, args, kwargs):
    source, target = args
    return (
        type(source) is type(target) is AffineQuantizedTensor
        and source.shape == target.shape
    )


if __name__ == "__main__":
    use_fp32()
    main(device="npu:0")
