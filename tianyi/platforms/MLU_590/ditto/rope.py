"""Apply Ditto's complex128 rotations in blocks of 2,048 video tokens."""

import ctypes

import torch

rotate = ctypes.CDLL("/opt/tianyi/ditto/rope.so").rotate
rotate.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
rotate.restype = None


class VideoRotaryEmbedding:
    def __init__(self):
        self.download = torch.mlu.Stream()
        self.upload = torch.mlu.Stream()
        self.inputs = torch.empty(
            (2, 2048, 5120), dtype=torch.bfloat16, pin_memory=True
        )
        self.outputs = torch.empty_like(self.inputs, pin_memory=True)
        self.ready = [torch.mlu.Event(), torch.mlu.Event()]
        self.sent = [None, None]

    def read(self, slot, block):
        with torch.mlu.stream(self.download):
            self.inputs[slot, : len(block)].copy_(block, non_blocking=True)
            self.ready[slot].record(self.download)

    def __call__(self, x, freqs, num_heads):
        if (
            x.shape != (1, len(freqs), 5120)
            or x.dtype != torch.bfloat16
            or num_heads != 40
        ):
            raise ValueError("Expected one BF16 video with 40 heads of width 128")
        if (
            freqs.shape[1:] != (1, 64)
            or freqs.dtype != torch.complex128
            or freqs.device.type != "cpu"
        ):
            raise ValueError("Expected 64 complex128 frequencies per token on CPU")
        phases = freqs.resolve_conj().resolve_neg().contiguous()
        result = torch.empty_like(x)
        stream = torch.mlu.current_stream()
        self.download.wait_stream(stream)
        self.upload.wait_stream(stream)
        blocks = x[0].contiguous().split(2048)
        self.read(0, blocks[0])
        for i, block in enumerate(blocks):
            slot = i % 2
            if i + 1 < len(blocks):
                self.read(1 - slot, blocks[i + 1])
            self.ready[slot].synchronize()
            if self.sent[slot] is None:
                self.sent[slot] = torch.mlu.Event()
            else:
                self.sent[slot].synchronize()
            start = i * 2048
            out = self.outputs[slot, : len(block)]
            rotate(
                self.inputs[slot].data_ptr(),
                phases[start].data_ptr(),
                out.data_ptr(),
                len(block),
                40,
                128,
            )
            with torch.mlu.stream(self.upload):
                result[0, start : start + len(block)].copy_(out, non_blocking=True)
                self.sent[slot].record(self.upload)
        stream.wait_stream(self.upload)
        return result
