"""Overlap Wan's CPU complex128 rotations with MLU transfers."""

import threading

import torch

from .wan_rotary import compile_rotation, rotate_torch

DTYPE_CODE = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}


class RotationBuffers:
    def __init__(self, x, rows, output_dtype):
        self.rows = rows
        self.down = torch.mlu.Stream(device=x.device)
        self.up = torch.mlu.Stream(device=x.device)
        self.ready = [torch.mlu.Event() for _ in range(2)]
        self.sent = [torch.mlu.Event() for _ in range(2)]
        self.pending = [False, False]
        shape = (2, rows, *x.shape[2:])
        self.inputs = torch.empty(shape, dtype=x.dtype, device="cpu", pin_memory=True)
        self.outputs = torch.empty_like(
            self.inputs, dtype=output_dtype, pin_memory=True
        )

    def download(self, x, slot, start):
        block = x[0, start : start + self.rows]
        with torch.mlu.stream(self.down):
            self.inputs[slot, : len(block)].copy_(block, non_blocking=True)
            self.ready[slot].record(self.down)

    def apply(self, x, phase, rotate):
        _, length, heads, dim = x.shape
        y = torch.empty_like(x, dtype=self.outputs.dtype)
        stream = torch.mlu.current_stream(x.device)
        self.down.wait_stream(stream)
        self.up.wait_stream(stream)
        try:
            self.download(x, 0, 0)
            for i, start in enumerate(range(0, length, self.rows)):
                slot = i % 2
                end = min(start + self.rows, length)
                if end < length:
                    self.download(x, 1 - slot, end)
                self.ready[slot].synchronize()
                # The previous upload must finish before the CPU rewrites this slot.
                if self.pending[slot]:
                    self.sent[slot].synchronize()
                count = end - start
                rotate(
                    self.inputs[slot].data_ptr(),
                    phase[start:end].data_ptr(),
                    self.outputs[slot].data_ptr(),
                    count,
                    count,
                    heads,
                    dim,
                    DTYPE_CODE[x.dtype],
                    DTYPE_CODE[self.outputs.dtype],
                )
                with torch.mlu.stream(self.up):
                    y[0, start:end].copy_(self.outputs[slot, :count], non_blocking=True)
                    self.sent[slot].record(self.up)
                    self.pending[slot] = True
        except BaseException:
            self.down.synchronize()
            self.up.synchronize()
            raise
        stream.wait_stream(self.up)
        stream.wait_stream(self.down)
        return y


def streamed_rotation(*, fp32_output=False, fp16=False):
    rotate = compile_rotation(fp16=fp16)
    lock = threading.Lock()
    buffers = {}

    def apply(x, phase, rows):
        batch, length, heads, dim = x.shape
        if phase.shape != (length, 1, dim // 2) or dim % 4 or not length or rows <= 0:
            raise ValueError("Invalid rotary embedding dimensions")
        if phase.dtype != torch.complex128 or phase.device.type != "cpu":
            raise ValueError("Expected complex128 frequencies on CPU")
        output_dtype = torch.float32 if fp32_output else x.dtype
        phase = phase.resolve_conj().resolve_neg().contiguous()
        if (
            rotate is None
            or batch != 1
            or x.device.type != "mlu"
            or x.dtype not in DTYPE_CODE
            or (x.dtype == torch.float16 and not fp16)
        ):
            return rotate_torch(x.cpu().to(output_dtype), phase).to(x.device)
        key = x.device, x.dtype, heads, dim, rows
        with lock:
            if key not in buffers:
                block = RotationBuffers(x, rows, output_dtype)
                result = block.apply(x, phase, rotate)
                if not torch.equal(
                    result.cpu(), rotate_torch(x.cpu().to(output_dtype), phase)
                ):
                    raise RuntimeError(
                        "Wan rotary kernel differs from complex128 rotation"
                    )
                buffers[key] = block
                return result
            return buffers[key].apply(x, phase, rotate)

    return apply
