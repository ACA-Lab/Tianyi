"""Animate a reference image with LTX-Video 0.9.8 13B Distilled on C500."""

import os
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.ltx_video_098 import run
from tianyi.models.ltx_video_098_13b_distilled import infer

if __name__ == "__main__":
    os.environ["VHS_FORCE_FFMPEG_PATH"] = get_ffmpeg_exe()
    run(Path(infer.__file__).parent, __doc__)
