"""Prepare and score COCO conditions with the 910B annotators."""

from evaluation.coco_control._benchmark import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(device="npu:0")
