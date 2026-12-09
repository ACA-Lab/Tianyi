"""Animate a reference with LTX-Video 0.9.7 Dev Q4_K_M on MetaX C500."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltxv_097_dev_q4_k_m import infer


def load_workflow(config):
    config["server_args"].extend(
        [
            "--disable-dynamic-vram",
            "--lowvram",
            "--disable-async-offload",
            "--reserve-vram",
            "8",
        ]
    )
    graph = json.loads(Path(infer.__file__).with_name("workflow.json").read_text())
    return config, graph


if __name__ == "__main__":
    run_image_workflow(
        Path(infer.__file__).parent,
        __doc__,
        image_node="1206",
        load_workflow=load_workflow,
        prompt_node="6",
        seed_nodes=("1507",),
        save_node="1336",
        output_key="gifs",
    )
