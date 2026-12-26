"""Animate a portrait from 81 pose guides with UniAnimate-DiT on MLU590."""

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    from tianyi.models.unianimate_dit.infer import main

    main(device="mlu:0")
