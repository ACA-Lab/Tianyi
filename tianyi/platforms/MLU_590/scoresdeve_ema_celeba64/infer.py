"""Generate images with Score SDE VE CelebA 64 on MLU590."""

from tianyi.models.scoresdeve_ema_celeba64.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
