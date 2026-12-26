"""Generate a Chinese drama clip from Canny guides on MLU590."""

import os

from tianyi.models.ltx23_chinese_drama_canny.infer import main
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

if __name__ == "__main__":
    os.environ["PATH"] = f"/opt/tianyi/ffmpeg44/bin:{os.environ['PATH']}"
    main(headless_server)
