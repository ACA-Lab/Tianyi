"""Generate image-conditioned videos with SkyReels V1 on MetaX C500."""

import os
from pathlib import Path

import imageio.plugins.ffmpeg  # noqa: F401 - register the export backend

from tianyi.models.skyreels_v1_hunyuan_i2v import infer

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/usr/bin/ffmpeg"
    infer.generate(
        Path(infer.__file__).with_name("config.json"), image_conditioned=True
    )
