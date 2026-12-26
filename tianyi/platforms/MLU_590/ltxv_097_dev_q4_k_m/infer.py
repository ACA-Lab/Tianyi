"""Animate a reference with LTXV 0.9.7 Dev Q4_K_M on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    headless_server(work, config)
    os.environ["VHS_FORCE_FFMPEG_PATH"] = "/opt/tianyi/ffmpeg42/bin/ffmpeg"


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_image_workflow(
        models / "ltxv_097_dev_q4_k_m",
        __doc__,
        image_node="1206",
        prompt_node="6",
        seed_nodes=("1507",),
        save_node="1336",
        output_key="gifs",
        prepare_adapter=prepare_server,
    )
