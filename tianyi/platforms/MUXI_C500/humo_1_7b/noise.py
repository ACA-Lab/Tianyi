"""Match the initial draw while keeping later draws in native MACA mode."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def match_initial_noise(noise, generator, *, dtype=torch.float32):
    with TemporaryDirectory(dir="/outputs") as folder:
        result = Path(folder) / "noise.pt"
        subprocess.run(
            [
                sys.executable,
                "-m",
                __name__,
                str(generator.initial_seed()),
                str(result),
                str(dtype).removeprefix("torch."),
                *(str(size) for size in noise.shape),
            ],
            env={**os.environ, "PYTORCH_ENABLE_SAME_RAND_A100": "1"},
            check=True,
        )
        values, state = torch.load(result, weights_only=True)
    noise.copy_(values)
    generator.set_state(state)


if __name__ == "__main__":
    seed, output, dtype, *shape = sys.argv[1:]
    rng = torch.Generator(device="cuda:0").manual_seed(int(seed))
    sample = torch.randn(
        *map(int, shape), device="cuda:0", dtype=getattr(torch, dtype), generator=rng
    )
    torch.save((sample.cpu(), rng.get_state()), output)
