"""Draw SD 1.x latents with the CPU generator from PyTorch 2.6."""

import sys

import torch


def main():
    torch.set_num_threads(1)
    for line in sys.stdin:
        generator = torch.Generator("cpu").manual_seed(int(line))
        noise = torch.randn((1, 4, 64, 64), generator=generator, dtype=torch.float16)
        sys.stdout.buffer.write(noise.numpy().tobytes())
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
