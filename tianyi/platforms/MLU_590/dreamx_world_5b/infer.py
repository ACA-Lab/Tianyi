"""Run DreamX's four-step causal camera pipeline on one MLU590."""

import sys

import torch

from tianyi.models.dreamx_world_5b.infer import main
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision


class NoiseSequence:
    """Keep the initial latent and all nine block draws on the same Philox stream."""

    def __init__(self, seed):
        self.seed = seed
        self.offset = 0

    def __call__(self, native):
        values, self.offset = normal_noise(self.seed, native.numel(), self.offset)
        values += 0.0  # CUDA adds the mean even for a zero-mean draw.
        return (
            torch.from_numpy(values).view_as(native).to(native.dtype).to(native.device)
        )


if __name__ == "__main__":
    for module in ("transformer_engine", "xformers", "deepspeed"):
        sys.modules[module] = None
    set_precision()
    torch.set_num_threads(8)
    main(device="mlu:0", noise_factory=NoiseSequence, swap_text=True)
