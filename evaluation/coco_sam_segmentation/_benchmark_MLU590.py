"""Prepare and score SAM regions with the MLU590 SAM checkpoint."""

from evaluation.coco_sam_segmentation._benchmark import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main("mlu:0")
