"""Generate images from HiDream O1 Image Dev FP8 on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.hidream_o1 import cast_fp8_weights, run

if __name__ == "__main__":
    run(
        Path(__file__).resolve().parents[3] / "models/hidream_o1_dev_fp8/config.json",
        __doc__,
        fp8_cast=cast_fp8_weights,
    )
