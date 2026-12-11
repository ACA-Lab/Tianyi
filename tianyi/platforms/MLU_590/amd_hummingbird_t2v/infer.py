"""Generate a video with AMD Hummingbird on MLU590."""

from tianyi.models.amd_hummingbird_t2v.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main("mlu:0", __doc__)
