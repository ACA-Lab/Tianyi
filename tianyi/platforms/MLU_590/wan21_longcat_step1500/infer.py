"""Generate Wan2.1 LongCat step 1500 video on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.wan21_longcat import run

if __name__ == "__main__":
    run(Path(__file__).parent.name)
