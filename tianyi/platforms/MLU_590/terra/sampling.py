"""Match the A100 random stream for Terra's one-token draws."""

import numpy as np
import torch

from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_subsequences

THREADS = 108 * 2048


def select_token(probabilities, seed, step):
    # Keep the original vocabulary indices after top-k filtering.
    indices = np.flatnonzero(probabilities)
    x, y, _, _ = philox_subsequences(seed, step, indices % THREADS)
    words = np.where(indices < THREADS, x, y).astype(np.float32)
    uniform = ((words.astype(np.float64) + 0.5) * 2**-32).astype(np.float32)
    eps = np.float32(2**-24)
    noise = np.where(uniform >= 1 - eps, eps, -np.log(uniform))
    return indices[np.argmax(probabilities[indices] / noise)]


native_multinomial = torch.multinomial


class TokenSampler:
    def __init__(self, seed):
        self.seed = seed
        self.step = 0

    def __call__(self, probabilities, num_samples):
        if num_samples != 1 or probabilities.shape != (1, 262145):
            raise ValueError("Expected a single Terra vocabulary distribution")
        native = native_multinomial(probabilities, num_samples)
        token = select_token(
            probabilities[0].detach().cpu().numpy(), self.seed, self.step
        )
        self.step += 1
        return torch.full_like(native, int(token))
