"""Quantize 128 by 128 activation tiles and project with INT8 weights."""

import torch

from .project import accumulate

_BLOCK = 128
_ROW_CHUNK = _BLOCK * 32


def quant_cuda(x, output=None, scales=None):
    """Implement the TurboDiffusion block quantizer on an MLU tensor."""
    if (
        x.ndim != 2
        or x.device.type != "mlu"
        or x.dtype not in (torch.bfloat16, torch.float16)
    ):
        raise ValueError("expected a two-dimensional BF16 or FP16 MLU activation")
    rows, cols = x.shape
    tile_rows = (rows + _BLOCK - 1) // _BLOCK
    tile_cols = (cols + _BLOCK - 1) // _BLOCK
    padded = torch.nn.functional.pad(
        x.float(), (0, tile_cols * _BLOCK - cols, 0, tile_rows * _BLOCK - rows)
    )
    blocks = padded.reshape(tile_rows, _BLOCK, tile_cols, _BLOCK)
    amax = blocks.abs().amax(dim=(1, 3))
    # A zero tile has zero dequantized contribution.
    denominator = torch.where(amax == 0, torch.ones_like(amax), amax)
    multiplier = torch.full_like(amax, 128.0) / denominator
    quantized = (
        (blocks * multiplier[:, None, :, None]).round().clamp(-128, 127).to(torch.int8)
    )
    quantized = quantized.reshape(padded.shape)[:rows, :cols].contiguous()
    inverse = amax / 128.0
    if output is not None and scales is not None:
        output.copy_(quantized)
        scales.copy_(inverse)
        return output, scales
    if output is not None or scales is not None:
        raise ValueError("provide both output buffers or neither")
    return quantized, inverse


def gemm_cuda(a, a_scales, b, b_scales, output):
    """Project INT8 activations with a scale per 128 by 128 block."""
    rows, inner = a.shape
    outputs, rhs_inner = b.shape
    tile_count = (inner + _BLOCK - 1) // _BLOCK
    if (
        inner != rhs_inner
        or output.shape != (rows, outputs)
        or output.dtype != torch.bfloat16
        or a_scales.shape != ((rows + _BLOCK - 1) // _BLOCK, tile_count)
        or b_scales.shape != ((outputs + _BLOCK - 1) // _BLOCK, tile_count)
        or a_scales.dtype != torch.float32
        or b_scales.dtype != torch.float32
        or any(t.device != a.device for t in (b, a_scales, b_scales, output))
    ):
        raise ValueError(
            "invalid TurboDiffusion INT8 linear tensor dimensions, devices or dtypes"
        )
    accumulate(a, a_scales, b, b_scales, output, _ROW_CHUNK)
