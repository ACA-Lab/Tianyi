"""Configure SD 1.5 ControlNet runtimes that used only Torch attention."""

import sys


def configure():
    for package in ("xformers", "deepspeed", "transformer_engine", "flash_attn"):
        sys.modules[package] = None

    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
