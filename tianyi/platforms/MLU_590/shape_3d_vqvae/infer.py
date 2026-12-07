"""Reconstruct the surface occupancy of an OBJ mesh on MLU590."""

from tianyi.models.shape_3d_vqvae.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
