"""Generate images with Score SDE VE CelebA-HQ Mask 64 on MLU590."""

from tianyi.models.scoresdeve_ema_celeba_hq_mask64.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
