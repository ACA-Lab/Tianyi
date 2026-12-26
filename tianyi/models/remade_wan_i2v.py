"""Animate a Wan2.1 reference with the 33-frame Remade evaluation workflow."""

import json
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.png_video import encode_frames


def load_workflow(config):
    family = json.loads(Path(__file__).with_suffix(".json").read_text())
    graph = family.pop("graph")
    adapter = config["adapter"]
    graph["2"]["inputs"]["lora_name"] = Path(adapter["filename"]).name
    if "negative_prompt" in config:
        graph["6"]["inputs"]["text"] = config["negative_prompt"]
    if "server_args" in config:
        family["server_args"] = config["server_args"]
    family["models"].append(adapter)
    return family, graph


def run_adapter(
    model_dir,
    description,
    *,
    prepare_adapter=None,
    encode=None,
    server_args=None,
    ffmpeg=None,
):
    run_image_workflow(
        model_dir,
        description,
        load_workflow=load_workflow,
        image_node="9",
        prompt_node="5",
        copy_input=True,
        seed_nodes=("12",),
        seed_field="seed",
        save_node="14",
        prepare_adapter=prepare_adapter,
        encode=encode or partial(encode_frames, ffmpeg=ffmpeg),
        server_args=server_args,
    )
