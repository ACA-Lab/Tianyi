"""Generate a four-frame Text2Video-Zero Avatar clip on MetaX C500."""

import os
from pathlib import Path

import torch

from tianyi.models.text2video_zero_avatar import infer

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/usr/bin/ffmpeg"
    torch.backends.cuda.matmul.allow_tf32 = False
    infer.generate(Path(infer.__file__).with_name("config.json"), __doc__)
