"""One ordered queue, 128 signed INT8 products per tile, FP32 block-scale accumulation."""

import ctypes as C
import os
import threading

import torch

from .int8_scale_accumulation import accumulate_dot_tiles

scratch_bytes = 0
plans = {}
owner = None
lib = None
workspace = None


def bind():
    global lib
    if lib is None:
        lib = C.CDLL("/opt/tianyi/turbodiffusion/wan22/plan.so")
        lib.turbo_prepare.argtypes = [
            C.c_void_p,
            C.c_int,
            C.c_int,
            C.c_int,
            C.POINTER(C.c_void_p),
            C.POINTER(C.c_size_t),
        ]
        lib.turbo_prepare.restype = C.c_int
        lib.turbo_submit.argtypes = [C.c_void_p] * 6 + [C.c_size_t]
        lib.turbo_submit.restype = C.c_int
        lib.turbo_close.argtypes = [C.c_void_p]
        lib.turbo_close.restype = None
    return lib


def plan(m, n, device):
    global owner, workspace, scratch_bytes
    queue = torch.mlu.current_stream(device).mlu_stream
    identity = (os.getpid(), threading.get_ident(), device, queue)
    if owner is None:
        owner = identity
    assert identity == owner and torch.mlu.current_device() == device.index
    if (m, n) not in plans:
        p, size = C.c_void_p(), C.c_size_t()
        status = bind().turbo_prepare(queue, m, n, 128, C.byref(p), C.byref(size))
        if status:
            raise RuntimeError(("cnnl prepare", status, m, n))
        plans[m, n] = p
        if size.value > scratch_bytes:
            # Replacements and pending users belong to the same queue.
            workspace = torch.empty(size.value, dtype=torch.uint8, device=device)
            scratch_bytes = size.value
    ptr = workspace.data_ptr() if workspace is not None else 0
    p = plans[m, n]
    y = torch.empty((m, n), dtype=torch.float32, device=device)
    dest = y.data_ptr()
    submit = lib.turbo_submit

    def dot(a, b):
        status = submit(p, queue, a.data_ptr(), b.data_ptr(), dest, ptr, scratch_bytes)
        if status:
            raise RuntimeError(("cnnl tile", status, m, n))
        return y

    return dot


def close():
    global owner, workspace, scratch_bytes
    # Called after the final host prediction. No new queue can touch these plans.
    assert (
        owner is not None and torch.mlu.current_stream(owner[2]).mlu_stream == owner[3]
    )
    for p in plans.values():
        lib.turbo_close(p)
    plans.clear()
    workspace = owner = None
    scratch_bytes = 0


def pack(x):
    assert x.dtype == torch.int8 and x.ndim == 2 and x.shape[1] % 128 == 0
    return x.reshape(x.shape[0], -1, 128).transpose(0, 1).contiguous()


def accumulate(a, sa, b, sb, output, chunk):
    rows, k = a.shape
    n = b.shape[0]
    if k % 128 or n % 128:
        raise ValueError("TurboWan INT8 dimensions must be multiples of 128")
    bp = pack(b)
    for row in range(0, rows, chunk):
        end = min(row + chunk, rows)
        ap = pack(a[row:end])
        dot = plan(end - row, n, a.device)
        acc = torch.zeros((end - row, n), dtype=torch.float32, device=a.device)
        # Keep the reduction order. The next projection reuses the same buffer.
        for i in range(k // 128):
            dots = dot(ap[i], bp[i])
            scales = sa[row // 128 : (end + 127) // 128, i][:, None] * sb[:, i][None, :]
            accumulate_dot_tiles(acc, dots, scales, 128)
        output[row:end].copy_(acc)
        del acc, ap, dot, dots
