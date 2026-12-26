"""Animate a reference image with the Pusa Wan2.2 V1 pipeline on MetaX C500."""

import os

from tianyi.models.pusa_wan22_v1.infer import main

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = (
        "/opt/tianyi/ltx23/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
    )
    main()
