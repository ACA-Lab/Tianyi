"""Run LingBot World V2 Causal Fast on four MetaX C500 cards."""

import os

from tianyi.models.lingbot_world_v2_causal_fast_diffusers.infer import main

if __name__ == "__main__":
    os.environ["MKL_NUM_THREADS"] = "8"
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/opt/maca/ffmpeg/bin/ffmpeg"
    os.environ["LD_LIBRARY_PATH"] += (
        ":/opt/maca/ffmpeg/lib:/opt/maca/ffmpeg/thirdparty/lib"
    )
    main()
