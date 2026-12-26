"""Edit an RGB image with the PanelPainter V3 Qwen 2511 workflow on MLU590."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/panelpainter"


def load_workflow(config):
    config["server_args"].extend(
        (
            "--disable-dynamic-vram",
            "--async-offload",
            "2",
            "--fp16-text-enc",
            "--use-pytorch-cross-attention",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "geometry",
            "qwen_sampler",
        )
    )
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="131",
        load_workflow=load_workflow,
        prompt_node="7",
        prompt_key="positive_prompt",
        seed_nodes=("7",),
        seed_field="seed",
        save_node="36",
        copy_input=True,
        prepare_adapter=headless_server,
        server_module="tianyi.platforms.MLU_590.panelpainter.server",
    )
