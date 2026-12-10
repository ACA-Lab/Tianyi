"""Bind a coefficient solver in ComfyUI's UniPC module."""

import torch


def solve_on_cpu(matrix, rhs):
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


def install(solve):
    from comfy.extra_samplers import uni_pc

    class SamplerLinalg:
        def __getattr__(self, name):
            return solve if name == "solve" else getattr(torch.linalg, name)

    class SamplerTorch:
        linalg = SamplerLinalg()

        def __getattr__(self, name):
            return getattr(torch, name)

    uni_pc.torch = SamplerTorch()
