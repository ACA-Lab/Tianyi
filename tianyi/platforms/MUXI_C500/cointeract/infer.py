"""Generate a speech-driven human–object interaction clip on MetaX C500."""

import os

from tianyi.models.cointeract.infer import main

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = (
        "/opt/tianyi/ltx23/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
    )
    os.environ["PATH"] = f"/opt/tianyi/cointeract/bin:{os.environ['PATH']}"
    main()
