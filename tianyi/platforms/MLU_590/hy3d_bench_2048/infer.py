"""Reconstruct one HY3D-Bench mesh on MLU590."""

import sys
from contextlib import contextmanager
from unittest.mock import patch

import torch

from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision


def initial_noise(shape, generator=None, device=None, dtype=None):
    # Advance the device stream before matching the A100 first draw.
    native = torch.randn(shape, generator=generator, device=device, dtype=dtype)
    values = normal_noise(torch.initial_seed(), 0, native.numel())
    return torch.from_numpy(values.reshape(shape)).to(native)


@contextmanager
def shape_pipeline():
    sys.modules.update(deepspeed=None, transformer_engine=None)
    from baselines.core import pipelines

    from tianyi.models.hy3d_bench_2048 import infer

    set_precision()
    with patch.object(pipelines, "randn_tensor", initial_noise):
        yield infer


def reconstruct(images, output):
    with shape_pipeline() as model:
        model.reconstruct(images, output)


if __name__ == "__main__":
    with shape_pipeline() as model:
        model.main()
