"""Generate images with Google NCSN++ FFHQ 1024 on MLU590."""

from tianyi.models.ncsnpp_ffhq_1024.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
