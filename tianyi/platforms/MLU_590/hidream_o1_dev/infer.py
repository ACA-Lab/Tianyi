"""Generate images with HiDream O1 Image Dev on MLU590."""

import sys
from pathlib import Path

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    for backend in (
        "apex",
        "deepspeed",
        "flash_attn",
        "flash_attn_interface",
        "transformer_engine",
        "xformers",
    ):
        sys.modules[backend] = None

    from tianyi.models.hidream_o1 import run

    set_precision()
    run(
        Path(__file__).resolve().parents[3] / "models/hidream_o1_dev/config.json",
        __doc__,
        device="mlu:0",
    )
