"""Configure the archived SD 1.5 Depth runtime."""

import sys


def configure():
    for package in ("xformers", "deepspeed", "transformer_engine", "flash_attn"):
        sys.modules[package] = None

    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
