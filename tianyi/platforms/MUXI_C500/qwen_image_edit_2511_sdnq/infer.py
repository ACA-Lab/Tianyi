"""Edit an image with the SDNQ UINT4 Qwen-Image-Edit-2511 checkpoint on C500."""

import json
import os
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.qwen_image_edit_2511_sdnq import infer

MODEL = Path(infer.__file__).resolve().parent


def load_workflow(config):
    config["custom_nodes"] = "/opt/tianyi/qwen-edit-sdnq/custom_nodes"
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    os.environ["MUXI_USE_HQQSVD_EAGER_INT8"] = "1"
    run_image_workflow(
        MODEL,
        __doc__,
        load_workflow=load_workflow,
        image_node="4",
        prompt_node="6",
        prompt_key="prompt",
        seed_nodes=("11",),
        seed_field="seed",
        save_node="13",
    )
