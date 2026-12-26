"""Generate a 480p clip with TurboWan 2.1 1.3B on MetaX C500."""

import os
from pathlib import Path

from tianyi.models.turbowan import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/turbowan21_13b_480p/config.json"

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/opt/tianyi/ffmpeg44/bin/ffmpeg"
    run_cli(CONFIG, __doc__)
