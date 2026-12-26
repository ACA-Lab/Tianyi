"""Generate a four-second SMPL motion on MLU590."""

from tianyi.models.hy_motion_1_0.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
