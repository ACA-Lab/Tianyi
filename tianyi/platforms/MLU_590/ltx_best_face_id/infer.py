"""Animate a reference portrait with LTX Best Face ID on MLU590."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx_best_face_id"


def load_workflow(config):
    config["custom_nodes"] = "/opt/tianyi/ltx-best-face-id/nodes"
    return config, json.loads((MODEL / "workflow.json").read_text())


def prepare_server(work, config):
    (work / "custom_nodes").mkdir()
    config["server_args"].extend(("--base-directory", work))
    headless_server(work, config)


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="12",
        prompt_node="5",
        seed_nodes=("14",),
        save_node="23",
        copy_input=True,
        load_workflow=load_workflow,
        prepare_adapter=prepare_server,
    )
