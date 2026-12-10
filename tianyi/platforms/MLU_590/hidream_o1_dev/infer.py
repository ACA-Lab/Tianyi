"""Generate images with HiDream O1 Image Dev on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.hidream_o1 import run_bf16

if __name__ == "__main__":
    run_bf16(
        Path(__file__).resolve().parents[3] / "models/hidream_o1_dev/config.json",
        __doc__,
    )
