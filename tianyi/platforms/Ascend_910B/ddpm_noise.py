"""Reproduce the A100 DDPM noise sequence on the host."""

import ctypes
import math
from contextlib import contextmanager

import torch
from diffusers.schedulers import scheduling_ddpm


class Philox:
    def __init__(self, seed, steps, *, offset=0):
        self.seed = seed
        self.steps = offset + steps
        self.index = offset
        self.end = offset
        self.fill = ctypes.CDLL("/opt/philox.so").noise
        self.fill.restype = None
        self.fill.argtypes = [ctypes.c_void_p, ctypes.c_uint64, *([ctypes.c_int] * 4)]

    def draw(self, shape, *, device, dtype, generator=None, **kwargs):
        batch = shape[0]
        elements = math.prod(shape[1:])
        if elements > 196608 or self.index >= self.steps:
            raise ValueError("Unexpected DDPM noise shape or step count")
        if self.index == self.end:
            # Limit the FP32 staging buffer to 32 million elements.
            count = min(
                self.steps - self.index, max(1, 32_000_000 // (batch * elements))
            )
            host = torch.empty((count, *shape), dtype=torch.float32, device="cpu")
            self.fill(host.data_ptr(), self.seed, self.index, count, batch, elements)
            self.buffer = host.to(device=device, dtype=dtype)
            self.start = self.index
            self.end += count
        sample = self.buffer[self.index - self.start]
        self.index += 1
        return sample


@contextmanager
def variance_noise(draw):
    # DDPMScheduler.step draws variance noise through its module-level helper.
    original = scheduling_ddpm.randn_tensor
    scheduling_ddpm.randn_tensor = draw
    try:
        yield
    finally:
        scheduling_ddpm.randn_tensor = original


@contextmanager
def scheduler_noise(seed, steps):
    stream = Philox(seed, steps)
    with variance_noise(stream.draw):
        yield stream.draw
        if stream.index != steps:
            raise RuntimeError(f"Expected {steps} DDPM draws, got {stream.index}")


@contextmanager
def sample_noise():
    from tianyi.platforms.Ascend_910B.noise import sfu_noise

    counter = 0

    def draw(shape, *, generator, device, dtype, **kwargs):
        nonlocal counter
        generators = generator if isinstance(generator, list) else [generator]
        if len(generators) != shape[0]:
            raise ValueError("DDPM needs one generator per image")
        # Each image fits in one Philox block per CUDA thread.
        images = [
            sfu_noise(
                shape[1:], generator=g, device="cpu", dtype=dtype, counter=counter
            )
            for g in generators
        ]
        counter += 1
        # The final zero-mean shift also maps negative zero to positive zero.
        return torch.stack(images).add_(0.0).to(device)

    with variance_noise(draw):
        yield draw
