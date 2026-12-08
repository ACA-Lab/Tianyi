"""Generate an LTX-2 clip with a camera move to the right."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx2_camera_dolly_right"


def prepare_server(work, config):
    config["server_args"].extend(("--async-offload", "2"))
    headless_server(work, config)


if __name__ == "__main__":
    run_text_to_video(
        MODEL, "4", __doc__, prepare_server, seed_nodes=("13",), save_node="19"
    )
