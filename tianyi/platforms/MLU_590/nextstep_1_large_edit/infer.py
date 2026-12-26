"""Edit one image with NextStep-1-Large-Edit on MLU590."""

from tianyi.models.nextstep_1_large_edit.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0", source="/opt/tianyi/nextstep")
