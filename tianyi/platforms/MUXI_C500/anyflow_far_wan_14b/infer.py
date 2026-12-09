"""Generate AnyFlow FAR Wan 14B videos on MetaX C500."""

import os

from tianyi.models.anyflow_far_wan_14b.infer import main

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/usr/bin/ffmpeg"
    main()
