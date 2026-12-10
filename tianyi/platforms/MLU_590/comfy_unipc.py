"""Bind a coefficient solver in ComfyUI's UniPC module."""

import torch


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
