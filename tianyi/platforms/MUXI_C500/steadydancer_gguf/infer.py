"""Animate a reference image from a pose video with SteadyDancer on MetaX C500."""

import os

from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.steadydancer_gguf.infer import main

if __name__ == "__main__":
    os.environ["VHS_FORCE_FFMPEG_PATH"] = get_ffmpeg_exe()
    main()
