"""Keep Meissonic's CPU multinomial draws on PyTorch 2.6 alongside MACA PyTorch."""

import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


class SchedulerTorch:
    def __init__(self, worker, directory):
        self.worker = worker
        self.directory = directory

    def __getattr__(self, name):
        return getattr(torch, name)

    def multinomial(self, probabilities, num_samples, generator):
        # The scheduler also draws Gumbel noise, so return the advanced CPU state.
        probabilities.numpy().tofile(self.directory / "probabilities")
        generator.get_state().numpy().tofile(self.directory / "state")
        print(*probabilities.shape, num_samples, file=self.worker.stdin, flush=True)
        if not self.worker.stdout.readline():
            raise RuntimeError("The CPU sampler exited during a draw")
        state = np.fromfile(self.directory / "state", dtype=np.uint8)
        generator.set_state(torch.from_numpy(state))
        tokens = np.fromfile(self.directory / "tokens", dtype=np.int64)
        return torch.from_numpy(tokens).reshape(-1, num_samples)


@contextmanager
def cpu_sampler(threads=8):
    env = dict(
        os.environ,
        PYTHONPATH="/opt/tianyi/torch-2.6-cpu",
        CUDA_VISIBLE_DEVICES="",
        MACA_VISIBLE_DEVICES="",
    )
    with TemporaryDirectory(dir="/dev/shm") as directory:
        with subprocess.Popen(
            [sys.executable, "-B", __file__, directory, str(threads)],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as worker:
            yield SchedulerTorch(worker, Path(directory))


def sample(directory, threads):
    if torch.__version__ != "2.6.0+cpu":
        raise RuntimeError("The scheduler requires the PyTorch 2.6 CPU sampler")
    torch.set_num_threads(threads)
    generator = torch.Generator(device="cpu")
    for line in sys.stdin:
        rows, columns, count = map(int, line.split())
        probabilities = torch.from_file(
            str(directory / "probabilities"), size=rows * columns, dtype=torch.float32
        ).view(rows, columns)
        state = np.fromfile(directory / "state", dtype=np.uint8)
        generator.set_state(torch.from_numpy(state))
        tokens = torch.multinomial(probabilities, count, generator=generator)
        tokens.numpy().tofile(directory / "tokens")
        generator.get_state().numpy().tofile(directory / "state")
        print("done", flush=True)


if __name__ == "__main__":
    sample(Path(sys.argv[1]), int(sys.argv[2]))
