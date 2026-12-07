"""Remove foreground occlusions with Obscura Remova on MLU590."""

import os

from tianyi.models.obscura_remova.infer import main
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

if __name__ == "__main__":
    os.environ["PATH"] = f"/opt/tianyi/ffmpeg44/bin:{os.environ['PATH']}"
    main(headless_server)
