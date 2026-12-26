"""Sample DiP ImageNet classes on MLU590."""

from tianyi.models.dip_imagenet.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main("mlu:0")
