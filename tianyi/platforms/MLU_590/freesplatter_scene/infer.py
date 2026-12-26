"""Estimate two camera poses with FreeSplatter-S on MLU590."""

from tianyi.models.freesplatter_scene.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision(convolution_tf32=False)
    main(device="mlu:0")
