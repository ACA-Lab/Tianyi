"""Generate an eight-frame VDO Hotshot-XL clip on MLU590."""

import sys
from pathlib import Path

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    # Select the original eager, unquantized pipeline.
    for backend in (
        "deepspeed",
        "transformer_engine",
        "xformers",
        "flash_attn",
        "bitsandbytes",
        "peft",
    ):
        sys.modules[backend] = None

    from tianyi.models.hotshot_video import generate

    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/vdo_hotshot_xl/config.json"
    generate(config, device="mlu:0")


if __name__ == "__main__":
    main()
