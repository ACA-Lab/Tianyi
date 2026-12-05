"""Run the learned COCO condition detectors on MLU590."""

import sys

from tianyi.platforms.MLU_590.controlnet import configure

from ._benchmark import ConditionImage, run
from .learned_lines import load_method


def load_protocol(name):
    if name == "depth":
        configure()
        from .depth import RelativeDepth

        return RelativeDepth(device="mlu:0", use_fast=False)
    if name == "segmentation":
        from tianyi.platforms.MLU_590.precision import set_precision

        from .segmentation import SemanticSegmentation

        set_precision()
        return SemanticSegmentation(device="mlu:0", use_fast=False, min_output_std=5)

    import torch_mlu  # noqa: F401

    return ConditionImage(load_method(name, device="mlu:0"))


if __name__ == "__main__":
    run(*sys.argv[1:], protocol_loader=load_protocol)
