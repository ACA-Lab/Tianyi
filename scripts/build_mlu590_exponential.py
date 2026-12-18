"""Build the seed-1 sampling stream once with PyTorch 2.6 on an A100."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from tianyi.platforms.MLU_590.cosmos_reason1_7b.sampling import (
    DIGEST,
    MAX_TOKENS,
    VOCAB_SIZE,
    cache_path,
)


def main():
    path = cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator(device="cuda:0").manual_seed(1)
    digest = hashlib.sha256()
    with TemporaryDirectory(dir=path.parent) as directory:
        output = Path(directory) / path.name
        with output.open("wb") as file:
            for _ in range(MAX_TOKENS):
                values = torch.empty(
                    (1, VOCAB_SIZE), device="cuda:0", dtype=torch.float32
                )
                values.exponential_(generator=generator)
                data = values.cpu().numpy().tobytes()
                digest.update(data)
                file.write(data)
        if digest.hexdigest() != DIGEST:
            raise RuntimeError(
                "Unexpected random stream. Use PyTorch 2.6 with CUDA 12.4 on A100."
            )
        output.replace(path)
    print(path)


if __name__ == "__main__":
    main()
