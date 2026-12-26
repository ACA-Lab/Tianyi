"""Run SAMA with the system FFmpeg used by the C500 video encoder."""

import os

from tianyi.models.sama_14b.infer import main

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/usr/bin/ffmpeg"
    main()
