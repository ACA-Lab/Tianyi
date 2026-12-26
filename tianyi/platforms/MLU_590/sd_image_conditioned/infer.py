"""Generate image variations with Lambda's original PLMS sampler on MLU590."""

from tianyi.models.sd_image_conditioned.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
