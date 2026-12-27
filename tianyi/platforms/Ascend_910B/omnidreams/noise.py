"""Match the storage order of the CUDA sampler on patchified video tensors."""

import torch

from tianyi.platforms.Ascend_910B.noise import PhiloxNoise


class OmniDreamsNoise(PhiloxNoise):
    def manual_seed(self, seed):
        self.generator.manual_seed(seed)
        self.counter = 0

    def like(self, x):
        # empty_like preserves the strides of dense views, including transposes.
        stride = torch.empty_like(x, device="meta").stride()
        values = self(x.shape, device="cpu", dtype=x.dtype)
        return values.as_strided(x.shape, stride).to(x.device)
