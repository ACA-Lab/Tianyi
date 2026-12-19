"""Generate a leftward camera move with LTX-2 and RES4LYF on MLU590."""

import shutil
from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx2_camera_dolly_left"


def prepare_server(work, config):
    nodes = work / "custom_nodes"
    nodes.mkdir()
    shutil.copytree("/opt/tianyi/res4lyf/RES4LYF", nodes / "RES4LYF")
    (nodes / "LTXVideo").symlink_to("/opt/ComfyUI-LTX/custom_nodes/LTXVideo")
    config["server_args"].extend(("--base-directory", work, "--async-offload", "2"))
    headless_server(work, config)


if __name__ == "__main__":
    run_text_to_video(
        MODEL,
        "6",
        __doc__,
        prepare_server,
        seed_nodes=("13", "22"),
        save_node="31",
        server_module="tianyi.platforms.MLU_590.ltx2_camera_dolly_left.server",
    )
