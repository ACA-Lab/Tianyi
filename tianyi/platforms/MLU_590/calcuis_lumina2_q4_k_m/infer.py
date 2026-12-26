"""Generate images with Calcuis Lumina 2 Q4_K_M on MLU590."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

MODEL = Path(__file__).resolve().parents[3] / "models/calcuis_lumina2_q4_k_m"


def load_workflow(config):
    config["custom_nodes"] = "/opt/tianyi/pig-encoder/nodes"
    config["server_args"].remove("--disable-smart-memory")
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "6",
        __doc__,
        load_workflow=load_workflow,
        prepare_adapter=prepare_native_server,
        seed_nodes=("3",),
        seed_field="seed",
        save_node="9",
        output_prefix="image",
        server_module="tianyi.platforms.MLU_590.comfy_z_image_server",
    )
