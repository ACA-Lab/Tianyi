"""Reconstruct a mesh from an image with Michelangelo on MLU590."""

from functools import partial

import torch_mlu  # noqa: F401

from tianyi.models.michelangelo.infer import main
from tianyi.models.michelangelo.infer import reconstruct as reconstruct_mesh

reconstruct = partial(reconstruct_mesh, device="mlu:0")

if __name__ == "__main__":
    main(reconstruct)
