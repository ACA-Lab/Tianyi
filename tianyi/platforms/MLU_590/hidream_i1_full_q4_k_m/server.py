"""Run the two small UniPC coefficient solves on CPU for MLU590."""

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def solve_coefficients(matrix, rhs):
    if matrix.device.type != "mlu":
        return torch.linalg.solve(matrix, rhs)
    size = matrix.shape[0]
    if (
        matrix.shape != (size, size)
        or size not in (1, 2, 3)
        or rhs.shape != (size,)
        or matrix.dtype != torch.float32
        or rhs.dtype != torch.float32
        or rhs.device != matrix.device
    ):
        raise ValueError("Expected a 1–3 dimensional FP32 UniPC coefficient system")
    return torch.linalg.solve(matrix.cpu(), rhs.cpu()).to(rhs.device)


class SamplerLinalg:
    solve = staticmethod(solve_coefficients)

    def __getattr__(self, name):
        return getattr(torch.linalg, name)


class SamplerTorch:
    linalg = SamplerLinalg()

    def __getattr__(self, name):
        return getattr(torch, name)


def prepare_sampler():
    from comfy.extra_samplers import uni_pc

    uni_pc.torch = SamplerTorch()


if __name__ == "__main__":
    run(prepare_sampler)
