"""Sample one binary code per VAREdit token in the A100 draw order."""

import numpy as np
import torch

from tianyi.platforms.Ascend_910B.noise import philox_pair


class Sampler:
    def manual_seed(self, seed):
        self.seed = seed
        self.step = 0
        return self

    def multinomial(self, probabilities, num_samples, replacement):
        if num_samples != 1 or not replacement or probabilities.shape[1:] != (2,):
            raise ValueError("VAREdit 2B samples one bit per token")
        if probabilities.dtype != torch.float32 or probabilities.numel() > 108 * 2048:
            raise ValueError("Expected one wave of FP32 probabilities on the A100")
        weights = probabilities.detach().cpu().numpy()
        if (
            not np.isfinite(weights).all()
            or (weights < 0).any()
            or (weights.sum(-1) == 0).any()
        ):
            raise ValueError(
                "Each token needs finite, nonnegative weights with a positive sum"
            )
        # Each scale consumes one Philox counter across all pairs of logits.
        words, _ = philox_pair(self.seed, probabilities.numel(), self.step)
        self.step += 1
        scale = np.float32(2**-32)
        uniform = words * scale + scale * 0.5
        exponentials = np.where(
            uniform >= 1 - 2**-24, np.float32(2**-24), -np.log(uniform)
        )
        scores = weights / exponentials.reshape(-1, 2)
        bits = scores.argmax(axis=1, keepdims=True)
        return torch.as_tensor(bits, dtype=torch.long, device=probabilities.device)
