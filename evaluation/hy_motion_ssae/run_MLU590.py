"""Run each SSAE stage in its own process to release the text encoders before judging."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    if sys.argv.pop(1) == "generate":
        from evaluation.hy_motion_ssae.generate import main
    else:
        from evaluation.hy_motion_ssae.score import main

    set_precision()
    main(device="mlu:0")
