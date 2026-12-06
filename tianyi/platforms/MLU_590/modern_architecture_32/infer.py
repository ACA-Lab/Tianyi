"""Generate architecture images with Modern Architecture 32 on MLU590."""

from tianyi.models.modern_architecture_32.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
