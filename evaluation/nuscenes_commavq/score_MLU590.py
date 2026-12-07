"""Score commaVQ with the MLU590 precision settings."""

from evaluation.nuscenes_commavq.score import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main("mlu:0")
