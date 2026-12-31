"""Use the A100 noise sequence for LittleNyima's reverse DDPM sampler."""

import torch

from tianyi.models.ddpm_anime_faces_64 import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


class SamplerTorch:
    def __getattr__(self, name):
        return getattr(torch, name)

    def draw(self, shape, device):
        noise = sfu_noise(
            shape,
            generator=torch.default_generator,
            device="cpu",
            dtype=torch.float32,
            counter=self.counter,
        )
        self.counter += 1
        return noise.add_(0.0).to(device)

    def randn(self, shape, *, device):
        # The sampler draws the initial image once, then one tensor per step.
        self.counter = 0
        return self.draw(shape, device)

    def randn_like(self, image):
        return self.draw(image.shape, image.device)


if __name__ == "__main__":
    use_fp32()
    infer.torch = SamplerTorch()
    try:
        infer.main(device="npu:0")
    finally:
        infer.torch = torch
