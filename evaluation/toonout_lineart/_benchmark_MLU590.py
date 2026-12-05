"""Prepare and score ToonOut lineart conditions on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

from ._benchmark import run

if __name__ == "__main__":
    set_precision()
    run(sys.argv[1], device="mlu:0", min_output_std=5)
