"""Generate a CausVid clip on MetaX C500."""

import os

from tianyi.models.causvid.infer import main

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/usr/bin/ffmpeg"
    main()
