"""Animate the X-Dance reference and pose pairs on MLU590."""

import os
from pathlib import Path

import imageio_ffmpeg

from tianyi.models.steadydancer_gguf.infer import main
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

NODES = Path("/opt/tianyi/steadydancer-gguf/custom_nodes")
PLUGINS = ("ComfyUI-WanVideoWrapper", "GGUF", "VideoHelperSuite")


def prepare_server(work, args):
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "1"
    os.environ["VHS_FORCE_FFMPEG_PATH"] = imageio_ffmpeg.get_ffmpeg_exe()
    args.extend(
        (
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            *PLUGINS,
        )
    )
    headless_server(work, {"server_args": args})


if __name__ == "__main__":
    main(prepare_server, custom_nodes=str(NODES))
