"""Use A100 class and token draws with AiM's MLU graph decoder."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_pair
from tianyi.platforms.MLU_590.precision import set_precision


class Sampler:
    def prepare_label(self, seed, label, classes):
        self.seed = seed
        self.counter = 1
        word, _ = philox_pair(seed, 0, 1)
        label.fill_(int(word[0]) % classes)

    def sample_token(self, probs, num_samples):
        # Advance the native generator once for each pair of CFG rows.
        torch.multinomial(probs, num_samples)
        words, _ = philox_pair(self.seed, self.counter, probs.numel())
        self.counter += 1
        uniform = words.astype(np.float32) * np.float32(2**-32) + np.float32(2**-33)
        noise = np.maximum(-np.log(uniform), np.float32(2**-24))
        noise = torch.from_numpy(noise).reshape_as(probs).to(probs.device)
        return torch.argmax(probs / noise, dim=1, keepdim=True)


def run(model):
    from models.stage2 import generation

    from tianyi.models.aim_imagenet import main

    set_precision()
    sampler = Sampler()
    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    with patch.object(generation, "sample_token", sampler.sample_token):
        main(config, device="mlu:0", prepare_label=sampler.prepare_label)
