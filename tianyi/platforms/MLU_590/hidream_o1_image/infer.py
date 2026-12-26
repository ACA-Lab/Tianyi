"""Edit a reference image with BF16 HiDream O1 on MLU590."""

import sys
from pathlib import Path

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    for backend in ("xformers", "deepspeed", "transformer_engine"):
        sys.modules[backend] = None

    from tianyi.models.hidream_o1 import run

    set_precision()
    run(
        Path(__file__).resolve().parents[3] / "models/hidream_o1_image/config.json",
        __doc__,
        editing=True,
        device="mlu:0",
    )
