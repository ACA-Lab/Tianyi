"""Generate a DimensionX orbit-left video on MetaX C500."""

import os

from tianyi.models.dimensionx.infer import main

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/opt/tianyi/ffmpeg44/bin/ffmpeg"
    main()
