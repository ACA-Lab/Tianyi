"""Generate a video from text with ContentV-8B on MLU590."""

from tianyi.models.contentv_8b.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(offload_device="mlu:0")
