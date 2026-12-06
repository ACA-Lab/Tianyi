"""Reconstruct a Gaussian splat from four posed images on MLU590."""

import torch

from tianyi.models.lgm.infer import main

DEVICE = torch.device("mlu:0")

if __name__ == "__main__":
    main(DEVICE)
