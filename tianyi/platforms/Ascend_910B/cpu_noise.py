"""Draw latents with the CPU generator from PyTorch 2.6."""

import math
import os
import subprocess
import sys

import torch


def cpu_noise(worker, seed, shape, dtype):
    size = math.prod(shape) * dtype.itemsize
    worker.stdin.write(
        f"{seed} {str(dtype).split('.')[-1]} {math.prod(shape)}\n".encode()
    )
    worker.stdin.flush()
    data = worker.stdout.read(size)
    if len(data) != size:
        raise RuntimeError("Incomplete latent from the PyTorch 2.6 CPU generator")
    return torch.frombuffer(bytearray(data), dtype=dtype).reshape(shape)


def start_generator():
    # PyTorch 2.12 and 2.6 produce different FP16 samples for the same CPU seed.
    return subprocess.Popen(
        [sys.executable, __file__],
        env={
            **os.environ,
            "PYTHONPATH": "/opt/cpu26:/opt/sd15",
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        },
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )


def main():
    torch.set_num_threads(1)
    generator = torch.Generator("cpu")
    for line in sys.stdin:
        seed, dtype, count = line.split()
        if seed != "None":
            generator.manual_seed(int(seed))
        noise = torch.randn(
            int(count), generator=generator, dtype=getattr(torch, dtype)
        )
        sys.stdout.buffer.write(noise.view(torch.uint8).numpy().tobytes())
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
