"""Generate video with AnimateDiff Motion Adapter v1.4 on MetaX C500."""

import os
from runpy import run_module

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/usr/bin/ffmpeg"
    run_module("tianyi.models.animatediff_motion_v14.infer", run_name="__main__")
