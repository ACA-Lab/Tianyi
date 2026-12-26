"""Prepare and score COCO conditions with the 910B annotators."""

import sys
from importlib import import_module

from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    dataset = sys.argv.pop(1)
    benchmark = import_module(f"evaluation.{dataset}._benchmark")
    benchmark.main(device="npu:0")
