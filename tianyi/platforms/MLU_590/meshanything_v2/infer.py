"""Simplify a mesh with MeshAnything V2 on MLU590."""

import torch_mlu  # noqa: F401

from tianyi.models.meshanything_v2.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main("mlu:0")
