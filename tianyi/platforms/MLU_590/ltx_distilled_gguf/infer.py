"""Run LTX 2.3 Distilled Q6_K on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server


def prepare_server(work, config):
    prepare_gguf_server(work, config)
    (work / "custom_nodes" / "ltx_sampling.py").symlink_to(
        Path(__file__).with_name("nodes.py")
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_text_to_video(models / "ltx_distilled_gguf", "4", __doc__, prepare_server)
