"""Animate a portrait with a driving video on MLU590."""

import sys

from tianyi.models.hunyuan_portrait.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    for name in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[name] = None
    set_precision()
    main()
