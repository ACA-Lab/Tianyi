"""Run the 480 × 480 WanVideoWrapper workflows for Remade image-to-video LoRAs."""

import json
import os
from pathlib import Path

import imageio_ffmpeg

from tianyi.models.comfy_video import COMFY, run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def run(model, description):
    directory = Path(__file__).resolve().parents[2] / "models" / model

    def load_workflow(config):
        config["server_args"] = ["--preview-method", "none"]
        config["custom_nodes"] = str(COMFY.parent / "custom_nodes")
        return config, json.loads((directory / "workflow.json").read_text())

    os.environ["VHS_FORCE_FFMPEG_PATH"] = imageio_ffmpeg.get_ffmpeg_exe()
    run_image_workflow(
        directory,
        description,
        image_node="18",
        load_workflow=load_workflow,
        prompt_node="16",
        prompt_key="positive_prompt",
        seed_nodes=("27",),
        seed_field="seed",
        save_node="48",
        output_key="gifs",
        copy_input=True,
        prepare_adapter=headless_server,
    )
