"""Generate images with HiDream-I1 Fast Q4_K_M on MLU590."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server

MODEL = Path(__file__).resolve().parents[3] / "models/hidream_i1_fast_q4_k_m"


def load_workflow(config):
    config["custom_nodes"][0] = "/opt/tianyi/pig-encoder/nodes"
    config["server_args"].append("--use-pytorch-cross-attention")
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "4",
        __doc__,
        load_workflow=load_workflow,
        prepare_adapter=prepare_gguf_server,
        seed_nodes=("7",),
        seed_field="seed",
        save_node="9",
        output_prefix="image",
        server_module="tianyi.platforms.MLU_590.comfy_z_image_server",
    )
