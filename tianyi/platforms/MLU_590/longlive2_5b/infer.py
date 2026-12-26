"""Generate a LongLive 2.0 clip on MLU590."""

from tianyi.models.longlive2_5b.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
