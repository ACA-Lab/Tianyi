"""Bind a style adapter to the 65-frame LTX-2 19B workflow."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow


def load_workflow(config):
    adapter = config["adapter"]
    shared = json.loads(Path(__file__).with_suffix(".json").read_text())
    graph = json.loads(Path(__file__).with_name("ltx19_t2v_workflow.json").read_text())
    shared["models"].append(adapter)
    graph["3"]["inputs"]["lora_name"] = Path(adapter["filename"]).name
    return shared, graph


def run(directory, description):
    run_text_workflow(directory, "5", description, load_workflow=load_workflow)
