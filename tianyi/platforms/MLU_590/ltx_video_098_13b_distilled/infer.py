"""Animate a reference image with LTX-Video 0.9.8 13B Distilled on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.ltx_video_098 import run

if __name__ == "__main__":
    run(Path(__file__).parent.name, __doc__)
