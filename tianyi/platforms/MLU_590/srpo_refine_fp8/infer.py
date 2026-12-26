"""Generate images with SRPO Refine FP8 on MLU590."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/srpo_refine_fp8"


def load_workflow(config):
    config["server_args"] = [
        "--disable-all-custom-nodes",
        "--reserve-vram",
        "2",
        "--async-offload",
        "0",
        "--highvram",
    ]
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "455",
        __doc__,
        prepare_adapter=headless_server,
        load_workflow=load_workflow,
        seed_nodes=("110",),
        seed_field="seed",
        save_node="559",
        output_prefix="image",
        server_module="tianyi.platforms.MLU_590.srpo_refine_fp8.server",
    )
