"""Configure the shared Kairos C500 runtime."""

import os

from transformers import utils
from transformers.utils import import_utils


def configure():
    utils.is_flash_attn_2_available = import_utils.is_flash_attn_2_available = (
        lambda: False
    )
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/usr/bin/ffmpeg"
