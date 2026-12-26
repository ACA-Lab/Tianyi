"""Generate six views from one image with Zero123++ v1.1 on MLU590."""

from tianyi.models.zero123plus_v11.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
