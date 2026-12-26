"""Animate a portrait from an image and an audio clip on MetaX C500."""

import os
from runpy import run_module

if __name__ == "__main__":
    os.environ["LIVETALK_SOURCE"] = "/opt/tianyi/livetalk"
    os.environ["ALAYA_USE_FA3"] = "0"
    os.environ["IMAGEIO_FFMPEG_EXE"] = (
        "/opt/tianyi/ltx23/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
    )
    run_module("tianyi.models.livetalk.infer", run_name="__main__")
