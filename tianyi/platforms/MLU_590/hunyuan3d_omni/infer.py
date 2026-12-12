"""Generate a mesh from an RGBA image and normalized bounding box on MLU590."""

from tianyi.models.hunyuan3d_omni.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu")
