"""Animate a still image with the LTX-2 19B Squish LoRA on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx2_squish"


def prepare_server(work, config):
    nodes = work / "custom_nodes"
    nodes.mkdir()
    (nodes / "LTXVideo").symlink_to("/opt/ComfyUI-LTX/custom_nodes/LTXVideo")
    config["server_args"].extend(("--base-directory", work))
    headless_server(work, config)


if __name__ == "__main__":
    run_image_to_video(
        MODEL,
        __doc__,
        image_node="24",
        prompt_node="5",
        prepare_adapter=prepare_server,
        server_module="tianyi.platforms.MLU_590.ltx2_squish.server",
    )
