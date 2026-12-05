"""Prepare and score COCO relative-depth maps on MLU590."""

import sys

from tianyi.platforms.MLU_590.controlnet_sd15_depth_coco25.runtime import configure


def main():
    configure()
    from ._benchmark import run
    from .depth import RelativeDepth

    run(*sys.argv[1:], protocol=RelativeDepth(device="mlu:0", use_fast=False))


if __name__ == "__main__":
    main()
