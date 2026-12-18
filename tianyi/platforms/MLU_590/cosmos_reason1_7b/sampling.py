"""Use the A100 exponential draws for single-token sampling on MLU590."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch

VOCAB_SIZE = 152064
# The first attempt allows 1024 tokens. Each of ten retries adds 256.
MAX_TOKENS = 1024 + 10 * 256
DIGEST = "177c68a4abf0f4eb6500480821ebe7b7bc6e2e58befc625b03837a742107a8b9"


def cache_path():
    home = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
    return home / "tianyi/a100-exponential/seed1-152064.f32"


@lru_cache(maxsize=1)
def noise():
    path = cache_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Build {path} on an A100 with python3 -m scripts.build_mlu590_exponential"
        )
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(8 << 20), b""):
            digest.update(block)
        if digest.hexdigest() != DIGEST:
            raise ValueError(f"Incorrect Cosmos Reason1 sampling data in {path}")
    return torch.from_file(
        str(path), size=MAX_TOKENS * VOCAB_SIZE, dtype=torch.float32
    ).view(MAX_TOKENS, VOCAB_SIZE)


class TokenSampling:
    def __init__(self, seed):
        if seed != 1:
            raise ValueError("The RoboVQA sampling stream uses seed 1")
        self.draws = iter(noise().unbind())

    def __call__(self, probs, num_samples):
        if (
            num_samples != 1
            or probs.shape != (1, VOCAB_SIZE)
            or probs.dtype != torch.float32
        ):
            raise ValueError("Expected one FP32 Cosmos Reason1 distribution")
        values = next(self.draws).to(probs.device)
        return (probs / values).argmax(-1, keepdim=True)
