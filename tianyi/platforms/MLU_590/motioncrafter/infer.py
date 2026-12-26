"""Run the deterministic MotionCrafter pipeline on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision


def prepare_device():
    for name in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[name] = None
    set_precision()
    return "mlu:0"


if __name__ == "__main__":
    device = prepare_device()
    from tianyi.models.motioncrafter.infer import main

    main(device)
