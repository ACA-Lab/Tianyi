"""Run DocuGAN on MLU590 and score with the archived CPU Inception extractor."""

from evaluation.rvlcdn_invoice.score import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(generation_device="mlu:0", feature_device="cpu")
