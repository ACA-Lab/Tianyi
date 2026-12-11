"""Generate a video with the Wan 1.3B epoch-14 transformer on MetaX C500."""

import os

from tianyi.models.wan_1_3b_exp_e14.infer import main

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = (
        "/opt/tianyi/ltx23/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
    )
    main()
