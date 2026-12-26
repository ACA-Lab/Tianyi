"""Generate an 81-frame video with Wan 1.3B Motion Helper on MLU590."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

MODEL = Path(__file__).resolve().parents[3] / "models/wan_13b_motion_helper"


def load_workflow(config):
    config["custom_nodes"] = ["wan_13b_motion_helper/nodes"]
    return config, json.loads((MODEL / "workflow.json").read_text())


def prepare_server(work, config):
    prepare_native_server(work, config)
    nodes = work / "custom_nodes"
    (nodes / "VideoHelperSuite").symlink_to(
        "/opt/tianyi/ltx-distilled-gguf/custom_nodes/VideoHelperSuite",
        target_is_directory=True,
    )


if __name__ == "__main__":
    run_text_to_video(
        MODEL,
        "6",
        __doc__,
        load_workflow=load_workflow,
        prepare_adapter=prepare_server,
        server_module=f"{__package__}.server",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        output_key="gifs",
        output_prefix="wan-motion",
    )
