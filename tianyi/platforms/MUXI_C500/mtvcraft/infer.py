"""Generate an MTVCraft video from a speech recording on MetaX C500."""

import os

from tianyi.models.mtvcraft.infer import main

if __name__ == "__main__":
    os.environ["TIANYI_MTVCRAFT_SOURCE"] = "/opt/tianyi/mtvcraft"
    os.environ["PATH"] = "/opt/tianyi/ffmpeg44/bin:" + os.environ["PATH"]
    os.environ["DS_ACCELERATOR"] = "cuda"
    os.environ["MKL_NUM_THREADS"] = "8"
    main()
