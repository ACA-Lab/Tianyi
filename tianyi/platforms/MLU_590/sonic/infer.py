"""Animate a portrait with Sonic and RIFE on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    for package in ("peft", "xformers", "flash_attn", "transformer_engine"):
        sys.modules[package] = None
    set_precision()

    from tianyi.models.sonic.infer import main

    main()
