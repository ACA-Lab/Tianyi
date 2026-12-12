"""Build the LTX-2 city depth guides with DepthCrafter on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    set_precision()
    from ._prepare import main

    main(device="mlu:0")
