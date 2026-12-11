"""Generate Vintage VHS video on MetaX C500."""

import os
from pathlib import Path

from tianyi.models.remade_wan_t2v import run_adapter

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/remade_vintage_vhs"

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = (
        "/opt/tianyi/ltx23/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
    )
    run_adapter(MODEL_DIR, __doc__)
