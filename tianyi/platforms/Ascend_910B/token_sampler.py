"""Share the 32 MiB token probability matrix with the CPU sampling process."""

import os
import subprocess
import sys
from contextlib import contextmanager
from unittest.mock import patch

import torch

TOKENS = 32 * 32
VOCAB_SIZE = 8192


def probabilities(fd):
    return torch.from_file(
        f"/proc/self/fd/{fd}",
        shared=True,
        size=TOKENS * VOCAB_SIZE,
        dtype=torch.float32,
    ).view(TOKENS, VOCAB_SIZE)


class TokenSampler:
    def __init__(self, worker, probs):
        self.worker = worker
        self.probs = probs

    def draw(self, dtype, generator):
        state = generator.get_state().numpy().tobytes()
        stream = self.worker.stdin
        stream.write(f"{dtype} {len(state)}\n".encode())
        stream.write(state)
        stream.flush()
        size = len(state) + TOKENS * dtype.itemsize
        result = bytearray(self.worker.stdout.read(size))
        if len(result) != size:
            raise RuntimeError("Incomplete token sample from PyTorch 2.6")
        generator.set_state(
            torch.frombuffer(result, dtype=torch.uint8, count=len(state))
        )
        return torch.frombuffer(result, dtype=dtype, offset=len(state))

    def multinomial(self, probs, count, generator):
        if count != 1 or probs.shape != self.probs.shape:
            raise ValueError("Expected one draw per image token")
        self.probs.copy_(probs)
        return self.draw(torch.int64, generator).view(TOKENS, 1)

    def uniform(self, tensor, generator):
        return self.draw(tensor.dtype, generator).view_as(tensor)


@contextmanager
def token_sampler(scheduler):
    fd = os.memfd_create("token_probs")
    try:
        probs = probabilities(fd)
        env = {
            **os.environ,
            "PYTHONPATH": "/opt/cpu26:/opt/sd15",
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        }
        with subprocess.Popen(
            [sys.executable, __file__, str(fd)],
            env=env,
            pass_fds=(fd,),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as worker:
            sampler = TokenSampler(worker, probs)
            with patch.object(scheduler, "sampler", sampler, create=True):
                yield sampler
    finally:
        os.close(fd)


def serve(fd):
    torch.set_num_threads(4)
    probs = probabilities(fd)
    generator = torch.Generator("cpu")
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    for header in source:
        dtype, size = header.decode().split()
        state = bytearray(source.read(int(size)))
        generator.set_state(torch.frombuffer(state, dtype=torch.uint8))
        if dtype == "torch.int64":
            data = torch.multinomial(probs, 1, generator=generator)
        else:
            data = torch.empty(
                (1, TOKENS), dtype=getattr(torch, dtype.removeprefix("torch."))
            )
            data.uniform_(generator=generator)
        sink.write(generator.get_state().numpy().tobytes())
        sink.write(data.numpy().tobytes())
        sink.flush()


if __name__ == "__main__":
    serve(int(sys.argv[1]))
