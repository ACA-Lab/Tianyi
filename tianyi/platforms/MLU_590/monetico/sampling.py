"""Run Monetico's CPU token draws with the PyTorch version used on A100."""

import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


def serve(directory):
    if not torch.__version__.startswith("2.6.0"):
        raise RuntimeError("Monetico sampling requires PyTorch 2.6.0")
    torch.set_num_threads(8)
    generator = torch.Generator(device="cpu")
    for line in sys.stdin:
        rows, columns = map(int, line.split())
        probs = torch.from_file(
            str(directory / "probs"), size=rows * columns, dtype=torch.float32
        ).view(rows, columns)
        state = np.fromfile(directory / "state", dtype=np.uint8)
        generator.set_state(torch.from_numpy(state))
        tokens = torch.multinomial(probs, 1, generator=generator)
        tokens.numpy().tofile(directory / "tokens")
        generator.get_state().numpy().tofile(directory / "state")
        print("done", flush=True)


@contextmanager
def token_sampler():
    # Keep one CPU worker for the batch. The transformer and VQ decoder stay on MLU.
    env = {**os.environ, "PYTHONPATH": "/opt/tianyi/cosmos-h-resize"}
    with (
        TemporaryDirectory(dir="/dev/shm") as work,
        subprocess.Popen(
            [sys.executable, "-S", __file__, work],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as worker,
    ):
        directory = Path(work)

        def draw(probs, count, *, generator):
            if count != 1 or probs.device.type != "cpu" or probs.dtype != torch.float32:
                raise ValueError("Expected one token per row of FP32 CPU probabilities")
            rows, columns = probs.shape
            probs.contiguous().numpy().tofile(directory / "probs")
            generator.get_state().numpy().tofile(directory / "state")
            print(rows, columns, file=worker.stdin, flush=True)
            if worker.stdout.readline() != "done\n":
                raise RuntimeError("Monetico token sampler stopped")
            state = np.fromfile(directory / "state", dtype=np.uint8)
            generator.set_state(torch.from_numpy(state))
            tokens = np.fromfile(directory / "tokens", dtype=np.int64)
            return torch.from_numpy(tokens).view(rows, 1)

        yield draw


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
