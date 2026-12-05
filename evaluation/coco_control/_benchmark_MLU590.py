"""Run the learned COCO condition detectors on MLU590."""

import sys

from tianyi.platforms.MLU_590.controlnet_sd15_depth_coco25.runtime import configure


def main():
    mode, model = sys.argv[1:]
    if model == "controlnet_sd15_depth_coco25":
        configure()
        from .depth import RelativeDepth

        protocol = RelativeDepth(device="mlu:0", use_fast=False)
    else:
        import torch_mlu  # noqa: F401

        from ._benchmark import ConditionImage
        from .learned_lines import load_method

        protocol = ConditionImage(load_method("lineart", device="mlu:0"))

    from ._benchmark import run

    run(mode, model, protocol=protocol)


if __name__ == "__main__":
    main()
