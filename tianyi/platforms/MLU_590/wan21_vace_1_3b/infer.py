"""Run Wan2.1 VACE 1.3B Diffusers on MLU590."""

from tianyi.models.wan21_vace_1_3b.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
