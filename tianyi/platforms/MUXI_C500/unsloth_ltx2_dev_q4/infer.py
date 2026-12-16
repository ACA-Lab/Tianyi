"""Generate synchronized audio and video with Unsloth LTX-2 Dev Q4_K_M on C500."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.unsloth_ltx2_dev_q4 import infer

MODEL_DIR = Path(infer.__file__).parent


def load_workflow(config):
    # Keep ComfyUI's CPU draws for the initial audio and video latents.
    ancestral = Path(__file__).resolve().parent.parent / "ltx2_fluid_burst/nodes"
    config["custom_nodes"] = [config["custom_nodes"], str(ancestral)]
    return config, json.loads((MODEL_DIR / "workflow.json").read_text())


if __name__ == "__main__":
    run_text_workflow(
        MODEL_DIR,
        "4",
        __doc__,
        load_workflow=load_workflow,
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
            "connectors",
            "ancestral.py",
        ),
    )
