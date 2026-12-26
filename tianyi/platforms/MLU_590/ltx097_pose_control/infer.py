"""Run the LTX 0.9.7 pose workflow on MLU590."""

import json
import os
import sys
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.comfy_video import comfy_server
from tianyi.models.ltx097_pose_control.infer import generate
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def pose_server(work, args):
    headless_server(work, {"server_args": args})
    args.extend(("--base-directory", "/opt/tianyi/ltx097-depth"))
    return comfy_server(
        work, args, server_module="tianyi.platforms.MLU_590.ltx097_pose_control.server"
    )


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    os.environ["TIANYI_POSE_LATENTS"] = str(cache)
    os.environ["VHS_FORCE_FFMPEG_PATH"] = get_ffmpeg_exe()
    generate(json.loads((cache / "requests.json").read_text()), server=pose_server)
