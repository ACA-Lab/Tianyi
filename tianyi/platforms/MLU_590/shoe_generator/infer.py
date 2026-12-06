"""Generate footwear images with Shoe Generator on MLU590."""

from tianyi.models.shoe_generator.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
