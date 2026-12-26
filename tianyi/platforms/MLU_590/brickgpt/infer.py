"""Generate a BrickGPT structure with the A100 token sampler on MLU590."""

from unittest.mock import patch

import numpy as np
import torch

from tianyi.models.brickgpt.infer import generate, main
from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_subsequences
from tianyi.platforms.MLU_590.precision import set_precision


class TokenSampler:
    def __init__(self, seed):
        self.seed = seed
        self.counter = 0

    def __call__(self, probs, num_samples):
        if probs.shape != (1, 128256) or num_samples != 1:
            raise ValueError("BrickGPT samples one token from a single prompt")
        values = probs[0].detach().cpu().numpy()
        tokens = np.flatnonzero(values)
        # CUDA indexes Philox by vocabulary ID, including masked tokens.
        words, *_ = philox_subsequences(self.seed, self.counter, tokens)
        self.counter += 1
        uniform = words.astype(np.float32) * np.float32(2**-32) + np.float32(2**-33)
        noise = np.maximum(-np.log(uniform), np.float32(2**-24))
        token = tokens[np.argmax(values[tokens] / noise)]
        return torch.tensor([[token]], dtype=torch.long, device=probs.device)


def generate_structure(model, prompt, seed, output):
    with patch.object(torch, "multinomial", TokenSampler(seed)):
        return generate(model, prompt, seed, output)


if __name__ == "__main__":
    set_precision()
    main(device="mlu:0", generate_fn=generate_structure)
