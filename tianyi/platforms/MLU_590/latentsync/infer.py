"""Synchronize a face video with a speech track on MLU590."""

import sys

from tianyi.models.latentsync.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules["xformers"] = None
    set_precision()
    main(device="mlu:0")
