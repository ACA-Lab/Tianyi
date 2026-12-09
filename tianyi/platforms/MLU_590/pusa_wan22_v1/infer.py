"""Animate a reference image with Pusa Wan2.2 V1 on MLU590."""

from tianyi.models.pusa_wan22_v1.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
