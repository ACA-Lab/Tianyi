"""Segment a NIfTI volume with the VoxTell embedding bank on MLU590."""

from tianyi.models.voxtell.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
