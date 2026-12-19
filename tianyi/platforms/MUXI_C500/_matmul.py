"""Match the A100 accumulation order for FP16 and BF16 projections."""

import ctypes

library = ctypes.CDLL("/opt/tianyi/c500-matmul.so")
_batched_mm = library.batched_mm
_batched_mm.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 3
_batched_mm.restype = None


def matmul(x, weight, *, kernel=_batched_mm):
    x = x.detach().cpu().float().contiguous()
    weight = weight.detach().cpu().float().contiguous()
    rows, width = x.shape[-2:]
    cols = weight.size(-1)
    if x.shape[:-2] != weight.shape[:-2] or width != weight.size(-2):
        raise ValueError(f"Incompatible matrix shapes {x.shape} and {weight.shape}")
    if width % 8 or cols % 16:
        raise ValueError("Expected groups of 8 inputs and 16 output columns")
    output = x.new_empty((*x.shape[:-1], cols))
    kernel(
        x.numel() // (rows * width),
        rows,
        width,
        cols,
        x.data_ptr(),
        weight.data_ptr(),
        output.data_ptr(),
    )
    return output
