"""Animate a photo with LTX 2.3 and the 10Eros delta adapter on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltx_video import save_at_24fps
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server


def prepare_server(work, config):
    prepare_native_server(work, config)
    config["server_args"].extend(("--disable-dynamic-vram", "--async-offload", "2"))
    (work / "custom_nodes" / "ltx_10eros.py").symlink_to(
        Path(__file__).with_name("nodes.py")
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_image_to_video(
        models / "ltx_10eros",
        __doc__,
        image_node="7",
        prompt_node="4",
        prepare_adapter=prepare_server,
        server_module="tianyi.platforms.MLU_590.ltx23_style_server",
        encode=save_at_24fps,
    )
