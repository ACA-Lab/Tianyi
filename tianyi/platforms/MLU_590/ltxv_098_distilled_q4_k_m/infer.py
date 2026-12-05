"""Animate an image with LTX-Video 0.9.8 Distilled Q4_K_M on MLU590."""

import os
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    headless_server(work, config)
    os.environ["VHS_FORCE_FFMPEG_PATH"] = get_ffmpeg_exe()
    os.environ["TIANYI_MLU_LTX_LIMIT_GUIDE_ATTENTION"] = "1"


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_image_workflow(
        models / "ltxv_098_distilled_q4_k_m",
        __doc__,
        image_node="1206",
        prompt_node="6",
        seed_nodes=("1507",),
        save_node="1599",
        output_key="gifs",
        prepare_adapter=prepare_server,
    )
