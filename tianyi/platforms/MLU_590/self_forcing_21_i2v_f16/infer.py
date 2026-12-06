"""Animate a reference image with Self-Forcing 2.1 F16 GGUF on MLU590."""

import json
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltxv_webp import encode_webp
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/self_forcing_21_i2v_f16"


def load_workflow(config):
    config["custom_nodes"] = "/opt/tianyi/ltx-distilled-gguf/custom_nodes"
    config["server_args"].extend(
        ("--disable-all-custom-nodes", "--whitelist-custom-nodes", "GGUF")
    )
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="4",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="12",
        load_workflow=load_workflow,
        prepare_adapter=headless_server,
        encode=partial(encode_webp, fps=16),
    )
