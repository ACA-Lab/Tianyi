"""Draw latents with the CPU generator from PyTorch 2.6."""

import math
import os
import subprocess
import sys
from contextlib import contextmanager

import torch


def cpu_noise(worker, seed, shape, dtype):
    size = math.prod(shape) * dtype.itemsize
    generator = seed if isinstance(seed, torch.Generator) else None
    if generator is not None:
        state = generator.get_state().numpy().tobytes()
        seed = f"state:{len(state)}"
    worker.stdin.write(
        f"{seed} {str(dtype).split('.')[-1]} {math.prod(shape)}\n".encode()
    )
    if generator is not None:
        worker.stdin.write(state)
    worker.stdin.flush()
    data = worker.stdout.read(size)
    if len(data) != size:
        raise RuntimeError("Incomplete latent from the PyTorch 2.6 CPU generator")
    if generator is not None:
        updated = worker.stdout.read(len(state))
        generator.set_state(torch.frombuffer(bytearray(updated), dtype=torch.uint8))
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


@contextmanager
def cpu_generator():
    """Keep each explicit CPU generator in sync across scheduler and Brownian draws."""
    original = torch.randn

    def draw(*shape, **kwargs):
        generator = kwargs.get("generator")
        if (
            generator is None
            or generator.device.type != "cpu"
            or torch.device(kwargs.get("device") or "cpu").type != "cpu"
            or kwargs.get("out") is not None
            or kwargs.get("requires_grad")
        ):
            return original(*shape, **kwargs)
        if not shape:
            shape = kwargs["size"]
        elif isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        dtype = kwargs.get("dtype") or torch.get_default_dtype()
        return cpu_noise(worker, generator, shape, dtype)

    with start_generator() as worker:
        torch.randn = draw
        try:
            yield
        finally:
            torch.randn = original


def main():
    torch.set_num_threads(1)
    generator = torch.Generator("cpu")
    for line in sys.stdin.buffer:
        seed, dtype, count = line.decode().split()
        if seed.startswith("state:"):
            size = int(seed.split(":")[1])
            state = sys.stdin.buffer.read(size)
            generator.set_state(torch.frombuffer(bytearray(state), dtype=torch.uint8))
        elif seed != "None":
            generator.manual_seed(int(seed))
        noise = torch.randn(
            int(count), generator=generator, dtype=getattr(torch, dtype)
        )
        sys.stdout.buffer.write(noise.view(torch.uint8).numpy().tobytes())
        if seed.startswith("state:"):
            sys.stdout.buffer.write(generator.get_state().numpy().tobytes())
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
