"""Run the learned COCO condition detectors on MLU590."""

import sys

from tianyi.platforms.MLU_590.controlnet_sd15_depth_coco25.runtime import configure

from ._benchmark import ConditionImage, run
from .learned_lines import load_method


def load_protocol(name):
    if name == "depth":
        configure()
        from .depth import RelativeDepth

        return RelativeDepth(device="mlu:0", use_fast=False)

    import torch_mlu  # noqa: F401

    return ConditionImage(load_method(name, device="mlu:0"))


if __name__ == "__main__":
    run(*sys.argv[1:], protocol_loader=load_protocol)
