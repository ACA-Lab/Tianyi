"""Predict a surface model from a satellite tile on one 910B."""

import torch

from tianyi.models.sat3dgen.infer import build_model, main

from ..device import use_fp32


def load_model():
    # Move the complete DINO backbone without Diffusers' CUDA device checks.
    return torch.nn.Module.to(build_model(), "npu:0").eval()


if __name__ == "__main__":
    use_fp32()
    main(load_model)
