"""Restore a sequence of rendered frames with Arm NSS on MLU590."""

from tianyi.models.arm_nss.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
