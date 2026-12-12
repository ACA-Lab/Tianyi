"""Generate video from a first frame with Allegro TI2V on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    sys.modules["transformer_engine"] = None

    from diffusers.utils import import_utils

    import_utils._xformers_available = False

    from tianyi.models.allegro_ti2v.infer import main

    set_precision()
    main("mlu:0")
