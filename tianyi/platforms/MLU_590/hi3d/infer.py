"""Generate a 16-frame Hi3D orbit from one image on MLU590."""

from tianyi.models.hi3d.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
