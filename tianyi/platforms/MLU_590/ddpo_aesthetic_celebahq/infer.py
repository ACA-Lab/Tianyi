"""Generate face images with DDPO Aesthetic CelebA-HQ on MLU590."""

from tianyi.models.ddpo_aesthetic_celebahq.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
