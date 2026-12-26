"""Generate a road-video continuation with Terra v2 on MetaX C500."""

import os

from tianyi.models.terra.infer import main


def configure_video():
    os.environ["IMAGEIO_FFMPEG_EXE"] = (
        "/opt/tianyi/ltx23/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
    )
    os.environ["PATH"] = f"/opt/tianyi/terra/bin:{os.environ['PATH']}"


if __name__ == "__main__":
    configure_video()
    main()
