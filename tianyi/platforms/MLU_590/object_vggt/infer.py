"""Predict poses and geometry from RGBA object views on MLU590."""

from tianyi.models.object_vggt.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
