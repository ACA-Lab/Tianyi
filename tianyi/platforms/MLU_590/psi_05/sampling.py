"""Match the A100 exponential draws used for PSI's RGB tokens."""

import numpy as np
import torch
from torch.overrides import TorchFunctionMode

from tianyi.platforms.MLU_590.a100_noise import cuda_log
from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_words


def exponential(seed, offset, count):
    # SM80 writes four groups of samples per pass, one value per thread.
    threads = 108 * 2048
    words = np.empty(count, dtype=np.uint32)
    for start in range(0, count, 4 * threads):
        size = min(threads, count - start)
        block = philox_words(seed, offset // 4, size)
        for i, values in enumerate(block):
            pos = start + i * size
            if pos >= count:
                break
            part = words[pos : pos + size]
            part[:] = values[: len(part)]
        offset += 4

    uniform = (words.astype(np.float32) + np.float32(0.5)) * np.float32(2**-32)
    eps = np.float32(2**-24)
    values = np.where(uniform >= 1 - eps, eps, -cuda_log(uniform))
    return torch.from_numpy(values).bfloat16(), offset


class RGBSampling(TorchFunctionMode):
    def __init__(self, seed):
        super().__init__()
        self.seed = seed
        self.offset = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        if func is not torch.multinomial or kwargs != {"num_samples": 1}:
            return result
        probs = args[0]
        if probs.device.type != "mlu" or probs.dtype != torch.bfloat16:
            return result
        # Keep the native generator advance and use the same exponential race as CUDA.
        noise, self.offset = exponential(self.seed, self.offset, probs.numel())
        return (probs / noise.reshape_as(probs).to(probs.device)).argmax(
            dim=-1, keepdim=True
        )
