"""Animate a reference image with the two-stage LTX-Video 0.9.8 13B Distilled workflow."""

from pathlib import Path

from tianyi.models.ltx_video_098 import run

if __name__ == "__main__":
    run(Path(__file__).parent, __doc__)
