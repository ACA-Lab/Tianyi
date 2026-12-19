"""Generate a clip with LTX-2 19B and its audio VAE on one MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx_2_19b"


def prepare_server(work, config):
    nodes = work / "custom_nodes"
    nodes.mkdir()
    (nodes / "LTXVideo").symlink_to("/opt/ComfyUI-LTX/custom_nodes/LTXVideo")
    config["server_args"].extend(("--base-directory", work, "--async-offload", "2"))
    headless_server(work, config)


if __name__ == "__main__":
    run_text_to_video(
        MODEL,
        "5",
        __doc__,
        prepare_server,
        server_module="tianyi.platforms.MLU_590.ltx_2_19b.server",
    )
