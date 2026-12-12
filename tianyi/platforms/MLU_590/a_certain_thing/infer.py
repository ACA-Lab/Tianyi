"""Generate images with A Certain Thing on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    for name in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[name] = None

    from tianyi.models.a_certain_thing.infer import main

    set_precision()
    main(device="mlu:0")
