"""Reconstruct a mesh from a front view on Ascend 910B."""

from tianyi.models.michelangelo.infer import main
from tianyi.models.michelangelo.infer import reconstruct as reconstruct_mesh
from tianyi.platforms.Ascend_910B.device import use_fp32


def reconstruct(images, output, seed=42):
    use_fp32()
    reconstruct_mesh(images, output, seed, device="npu:0")


if __name__ == "__main__":
    main(reconstruct)
