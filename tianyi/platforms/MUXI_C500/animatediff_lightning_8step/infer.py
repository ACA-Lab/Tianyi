"""Generate AnimateDiff-Lightning clips on MetaX C500."""

import os
from runpy import run_module

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = (
        "/opt/tianyi/ltx23/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
    )
    run_module("tianyi.models.animatediff_lightning_8step.infer", run_name="__main__")
