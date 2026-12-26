"""Map the SDNQ UINT4 rank-128 HQQ layer's INT8 dot to MLU."""

from functools import wraps

import torch
from hqqsvd.bitpack import unpack_uint4
from hqqsvd.linear import HQQSVDLinear

from tianyi.platforms.MLU_590.turbowan21_14b_480p.ops import int8_dot

SUPPORTED_WIDTHS = {(3072, 3072), (3072, 12288), (12288, 3072)}


def _quantize_rows(values):
    scale = values.abs().amax(dim=1, keepdim=True) * (1.0 / 127.0)
    quantized = (values / scale).round().clamp(-128, 127).to(torch.int8)
    return quantized, scale.to(torch.bfloat16)


@torch.library.custom_op("tianyi_mlu::sdnq_int8", mutates_args=())
def sdnq_int8(
    x: torch.Tensor,
    packed: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    rows, inputs = x.shape[-2:]
    outputs = bias.numel()
    if x.ndim != 3 or x.shape[0] != 1 or x.stride()[-2:] != (inputs, 1):
        raise ValueError("SDNQ INT8 expects one contiguous sequence")
    if rows <= 16 or (inputs, outputs) not in SUPPORTED_WIDTHS:
        raise ValueError("Unsupported SDNQ INT8 layer shape")
    shapes = ((outputs, 128), (128, inputs), (outputs, inputs // 128, 1))
    if (
        packed.shape != (outputs * inputs // 2,)
        or packed.dtype != torch.uint8
        or tuple(v.shape for v in (up, down, scale)) != shapes
        or zero.shape != scale.shape
        or any(
            t.device != x.device or t.dtype != torch.bfloat16
            for t in (x, up, down, scale, zero, bias)
        )
        or packed.device != x.device
        or not all(t.is_contiguous() for t in (packed, up, down, scale, zero, bias))
    ):
        raise ValueError("Invalid SDNQ UINT4 rank-128 operands")

    # Preserve the original BF16 SVD product and the fused FP32 weight decode.
    svd = torch.mm(up, down)
    codes = unpack_uint4(packed, scale.shape[:-1] + (inputs // scale.shape[1],))
    decoded = torch.addcmul(zero.float(), codes.float(), scale.float()).view(
        outputs, inputs
    )
    qx, sx = _quantize_rows(x.view(rows, inputs).float())
    qw, sw = _quantize_rows(svd.float() + decoded)
    accumulated = int8_dot(qx, qw).contiguous().float()
    scaled = (accumulated * sx.float()) * sw.T.float()
    return (scaled + bias.float()).to(torch.bfloat16).view(1, rows, outputs)


@sdnq_int8.register_fake
def _sdnq_shape(x, packed, up, down, scale, zero, bias):
    return x.new_empty((*x.shape[:-1], bias.shape[0]), dtype=torch.bfloat16)


def install():
    original = HQQSVDLinear._forward

    @wraps(original)
    def forward(layer, x):
        if (
            x.device.type != "mlu"
            or not layer.int8_matmul
            or x.numel() // x.shape[-1] <= 16
        ):
            return original(layer, x)
        if layer._nbits != 4 or layer.loras or layer.bias is None:
            raise ValueError(
                "SDNQ INT8 expects the original UINT4 checkpoint without LoRA"
            )
        return sdnq_int8(
            x,
            layer.weight,
            layer.svd_up,
            layer.svd_down,
            layer.scale,
            layer.zero_point,
            layer.bias,
        )

    HQQSVDLinear._forward = forward
