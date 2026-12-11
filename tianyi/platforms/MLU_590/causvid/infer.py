"""Run the three-step CausVid sampler on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    for name in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[name] = None
    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    set_precision()

    from tianyi.models.causvid.infer import main

    main("mlu:0")
