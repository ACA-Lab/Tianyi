"""Generate a Self-Forcing DMD video on one MLU590."""

from pathlib import Path

import torch

from tianyi.models.self_forcing_dmd import infer
from tianyi.models.wan_author_cli import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise


class VideoNoise:
    def __init__(self, seed):
        self.seed = seed
        self.offset = 0

    def draw_like(self, sample):
        values, self.offset = normal_noise(self.seed, sample.numel(), self.offset)
        # The zero-mean CUDA kernel adds +0 before rounding to BF16.
        noise = torch.from_numpy(values + 0.0).view(sample.shape)
        return noise.to(sample.dtype).to(sample.device)


if __name__ == "__main__":
    run_cli(
        Path("/opt/tianyi/self-forcing"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        Path("/outputs/self-forcing.mp4"),
    )
