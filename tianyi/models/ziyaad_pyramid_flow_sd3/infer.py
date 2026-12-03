"""Generate a 384p video with Ziyaad30 Pyramid-Flow SD3."""

from pathlib import Path

import torch
from pyramid_dit import PyramidDiTForVideoGeneration

from tianyi.models.pyramid_video import run_cli, tile_blocks


class JitteredPyramidFlow(PyramidDiTForVideoGeneration):
    def sample_block_noise(self, bs, ch, temp, height, width):
        gamma = self.scheduler.config.gamma
        identity = torch.eye(4)
        covariance = identity * (1 + gamma) - torch.ones(4, 4) * gamma + identity * 1e-4
        distribution = torch.distributions.MultivariateNormal(
            torch.zeros(4), covariance
        )
        count = bs * ch * temp * (height // 2) * (width // 2)
        return tile_blocks(distribution.sample((count,)), bs, ch, temp, height, width)


if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"), JitteredPyramidFlow)
