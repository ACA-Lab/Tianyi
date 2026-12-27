"""Reconstruct a 64³ occupancy grid with 3DVQVAE on Ascend 910B."""

from tianyi.models.shape_3d_vqvae.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(device="npu:0")
