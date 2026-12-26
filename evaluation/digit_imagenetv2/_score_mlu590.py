"""Score the DiGIT split with FP32 Inception features on MLU590."""

from evaluation.digit_imagenetv2.score import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main("mlu")
