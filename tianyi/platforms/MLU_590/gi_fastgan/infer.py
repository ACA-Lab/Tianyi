"""Generate synthetic endoscopy images and masks on MLU590."""

from tianyi.models.gi_fastgan.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
