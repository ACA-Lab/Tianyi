"""Decode the DFloat11 exponent stream on the active MLU queue."""

import ctypes
from functools import cache

import torch


@cache
def load_kernel():
    kernel = ctypes.CDLL("/opt/tianyi/dfloat11/decoder.so").launch_dfloat_current_queue
    kernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    kernel.restype = ctypes.c_int
    return kernel


def decode(module, output, threads_per_block, bytes_per_thread):
    if tuple(threads_per_block) != (512,) or bytes_per_thread != 8:
        raise ValueError("only original 512-thread/8-byte format supported")
    names = ("luts", "encoded_exponent", "sign_mantissa", "output_positions", "gaps")
    values = [getattr(module, name) for name in names]
    device = output.device
    if (
        device.type != "mlu"
        or output.dtype != torch.bfloat16
        or not output.is_contiguous()
    ):
        raise ValueError("expected contiguous MLU BF16 output")
    if any(
        t.device != device or t.dtype != torch.uint8 or not t.is_contiguous()
        for t in values
    ):
        raise ValueError("compressed inputs must be contiguous uint8 on same MLU")
    luts, codes, sm, positions, gaps = values
    if luts.ndim != 2 or luts.shape[1] != 256 or not 2 <= luts.shape[0] <= 16:
        raise ValueError("unsupported LUT")
    if positions.numel() % 4 or positions.numel() < 8 or output.numel() != sm.numel():
        raise ValueError("invalid positions/output size")
    count = positions.numel() // 4
    if (count - 1) != (codes.numel() + 4095) // 4096:
        raise ValueError("section count does not match encoded byte length")
    if ((count - 2) * 512 * 5 // 8) + 1 >= gaps.numel():
        raise ValueError("gap array too short")
    status = torch.zeros(count - 1, dtype=torch.int32, device=device)
    stream = torch.mlu.current_stream(device)
    # Input and output references remain live until the CNRT queue has synced.
    rc = load_kernel()(
        stream.mlu_stream,
        luts.data_ptr(),
        luts.shape[0],
        codes.data_ptr(),
        codes.numel(),
        sm.data_ptr(),
        sm.numel(),
        positions.data_ptr(),
        count,
        gaps.data_ptr(),
        gaps.numel(),
        output.data_ptr(),
        status.data_ptr(),
    )
    if rc:
        raise RuntimeError(f"MLU DFloat11 queue/launch failed: {rc}")
    errors = status.cpu()
    if bool((errors != 0).any()):
        raise RuntimeError(
            f"MLU DFloat11 section status: {torch.unique(errors).tolist()}"
        )
