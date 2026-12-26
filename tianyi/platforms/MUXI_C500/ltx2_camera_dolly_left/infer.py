"""Generate video with LTX-2 Camera Control Dolly Left on MetaX C500."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ltx2_camera_dolly_left"


def load_workflow(config):
    workflow = json.loads((MODEL_DIR / "workflow.json").read_text())
    # RES4LYF registers res_2s after ComfyUI creates the built-in sampler schema.
    for node in workflow.values():
        if node["class_type"] == "KSamplerSelect":
            node["class_type"] = "FrozenKSamplerSelect"
    return {**config, "custom_nodes": "/opt/tianyi/res4lyf/nodes"}, workflow


if __name__ == "__main__":
    run_text_to_video(
        MODEL_DIR,
        "6",
        __doc__,
        load_workflow=load_workflow,
        seed_nodes=("13", "22"),
        save_node="31",
        extra_server_args=(
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
            "RES4LYF",
        ),
    )
