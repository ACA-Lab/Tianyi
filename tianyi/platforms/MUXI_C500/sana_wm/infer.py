"""Animate a reference image with SANA-WM on MetaX C500."""

import os

if __name__ == "__main__":
    os.environ["GDN_DISABLE_COMPILE"] = "1"
    os.environ["DISABLE_XFORMERS"] = "1"
    os.environ["SANA_WM_REFINER_FP8_STORAGE"] = "1"
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/opt/maca/ffmpeg/bin/ffmpeg"
    os.environ["LD_LIBRARY_PATH"] += (
        ":/opt/maca/ffmpeg/lib:/opt/maca/ffmpeg/thirdparty/lib"
    )

    from tianyi.models.sana_wm.infer import main

    main()
