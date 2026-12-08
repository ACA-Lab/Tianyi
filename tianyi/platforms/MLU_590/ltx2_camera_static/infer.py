"""Generate an LTX-2 clip with a fixed camera."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx2_camera_static"


def prepare_server(work, config):
    config["server_args"].remove("--disable-cuda-malloc")
    config["server_args"].extend(
        ("--disable-dynamic-vram", "--bf16-unet", "--async-offload", "2")
    )
    headless_server(work, config)


if __name__ == "__main__":
    run_text_to_video(MODEL, "5", __doc__, prepare_server)
