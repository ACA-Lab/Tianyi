"""Animate a reference image with RuneXX's two-stage LTX-2.3 graph."""

import json
import os
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx23_runexx_workflows"


def load_workflow(config):
    config["custom_nodes"] = "/opt/tianyi/ltx-runexx"
    return config, json.loads((MODEL / "workflow.json").read_text())


def prepare_server(work, config):
    prepare_native_server(work, config)
    config["server_args"].extend(
        ("--disable-dynamic-vram", "--use-pytorch-cross-attention")
    )
    (work / "custom_nodes/schedule.py").symlink_to(
        Path(__file__).with_name("schedule.py")
    )
    os.environ["VHS_FORCE_FFMPEG_PATH"] = (
        "/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
    )


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="167",
        prompt_node="352",
        prompt_key="value",
        seed_nodes=("114", "115"),
        save_node="140",
        output_key="gifs",
        copy_input=True,
        load_workflow=load_workflow,
        prepare_adapter=prepare_server,
        server_module="tianyi.platforms.MLU_590.ltx23_style_server",
    )
