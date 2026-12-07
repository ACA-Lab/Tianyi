"""Predict a 3D Gaussian scene with Apple SHARP on MLU590."""

from tianyi.models.apple_sharp.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
