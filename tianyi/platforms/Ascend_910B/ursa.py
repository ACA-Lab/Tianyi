"""Run URSA with the A100 token sampling order."""

import ctypes
import json
from pathlib import Path

import numpy as np
import torch

from tianyi.models.ursa import load_ursa
from tianyi.models.video_diffusion import read_requests, write_video
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import philox_words


class TokenSampler:
    """Keep URSA's integer, uniform and categorical draws on one Philox stream."""

    def __init__(self, seed):
        if torch.backends.cpu.get_cpu_capability() != "AVX512":
            raise RuntimeError("URSA's CPU sampler requires AVX-512")
        self.seed = seed % (1 << 64)
        self.offset = 0
        self.draw = ctypes.CDLL("/opt/tianyi/ursa/ursa-exponential.so").draw
        self.draw.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        self.draw.restype = None

    def reserve(self, size):
        # A100 launches blocks of 256 threads, each drawing four words at a time.
        stride = min(108 * 2048, 256 * ((size + 255) // 256))
        start = self.offset
        self.offset += 4 * ((size + 4 * stride - 1) // (4 * stride))
        return start, stride

    def token_words(self, size):
        start, stride = self.reserve(size)
        if size > stride:
            raise ValueError("URSA expects at most one token per Philox thread")
        return philox_words(self.seed, np.arange(size, dtype=np.uint64), start // 4)[0]

    def integer(self, latents, bound):
        codes = self.token_words(latents.numel()) % bound
        latents.copy_(torch.from_numpy(codes.astype(np.int64)).view_as(latents))

    def uniform(self, sample, dtype):
        words = self.token_words(sample.numel()).astype(np.float32)
        values = ((words + np.float32(0.5)) * np.float32(2**-32)).astype(np.float16)
        values[values == 1] = 0
        return torch.from_numpy(values).view_as(sample).to(sample.device, dtype=dtype)

    def exponentials(self, size):
        if not 0 < size < 2**31 or size % 64000:
            raise ValueError("Expected complete rows of 64,000 categories")
        values = torch.empty(size, dtype=torch.float16, device="cpu")
        start, stride = self.reserve(size)
        # TensorIterator reserves the parent offset before splitting at 2 GiB.
        if size > 2**30:
            for half in values.chunk(2):
                start, stride = self.reserve(half.numel())
                self.draw(half.data_ptr(), self.seed, start, half.numel(), stride)
        else:
            self.draw(values.data_ptr(), self.seed, start, size, stride)
        return values

    def categorical(self, prob):
        if prob.dtype != torch.float16 or prob.shape[-1] != 64000:
            raise ValueError("URSA expects FP16 probabilities over 64,000 codes")
        if not prob.numel():
            return torch.empty(prob.shape[:-1], device=prob.device, dtype=torch.long)
        rows = prob.flatten(0, -2)
        noise = self.exponentials(rows.numel()).view_as(rows)
        maxima = rows.amax(-1)
        if not torch.isfinite(maxima).all() or maxima.amin() <= 0 or rows.amin() < 0:
            raise ValueError("Invalid URSA sampling probabilities")
        # Draw the full stream before transferring chunks for the exponential race.
        indices = [
            (row / draw.to(prob.device)).argmax(-1)
            for row, draw in zip(rows.split(2048), noise.split(2048), strict=True)
        ]
        return torch.cat(indices).view(prob.shape[:-1])


def run(config_path, description):
    requests = read_requests(description)
    config = json.loads(config_path.read_text())
    use_fp32()
    pipe = load_ursa(config).to(torch.device("npu:0"))
    with torch.inference_mode():
        for row in requests:
            frames = pipe(
                prompt=config["prompt_prefix"] + row["prompt"],
                generator=TokenSampler(row["seed"]),
                **config["sampling"],
            ).frames[0]
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            write_video(frames, str(output), config["fps"])
