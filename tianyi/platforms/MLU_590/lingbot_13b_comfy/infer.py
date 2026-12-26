"""Animate a reference image with LingBot 1.3B on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltxv_webp import encode_webp_h264
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/lingbot_13b_comfy"
NODES = Path("/opt/tianyi/lingbot-comfy/ComfyUI_Rebels_LingBot")
FFMPEG = "/opt/tianyi/magictime/deps/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"


def prepare_server(work, config):
    nodes = work / "custom_nodes"
    nodes.mkdir()
    (nodes / NODES.name).symlink_to(NODES, target_is_directory=True)
    config["server_args"].extend(("--base-directory", work))
    headless_server(work, config)


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="1",
        prompt_node="3",
        prompt_key="prompt",
        seed_nodes=("4",),
        seed_field="seed",
        save_node="5",
        copy_input=True,
        prepare_adapter=prepare_server,
        server_module="tianyi.platforms.MLU_590.lingbot_13b_comfy.server",
        encode=partial(encode_webp_h264, fps=24, faststart=True, ffmpeg=FFMPEG),
    )
