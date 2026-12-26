"""Edit a video with SAMA-14B on one MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    for package in ("deepspeed", "flash_attn", "flash_attn_interface", "sageattention"):
        sys.modules[package] = None
    set_precision()

    from tianyi.models.sama_14b.infer import main

    main(device="mlu:0")
