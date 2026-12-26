"""Generate an LTX-2.3 Soft Enhance clip with audio on MetaX C500."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MUXI_C500.ltx23_pixar_toon.infer import save_video

PLATFORM = Path(__file__).resolve().parents[1]
MODEL_DIR = PLATFORM.parents[1] / "models/ltx23_soft_enhance"


def load_workflow(config):
    config["custom_nodes"] = [
        str(PLATFORM / "ltx2_fluid_burst/nodes"),
        str(PLATFORM / "ltx23_soft_enhance/nodes"),
    ]
    return config, json.loads((MODEL_DIR / "workflow.json").read_text())


if __name__ == "__main__":
    run_text_workflow(
        MODEL_DIR,
        "5",
        __doc__,
        load_workflow=load_workflow,
        encode=save_video,
        extra_server_args=(
            "--disable-cuda-malloc",
            "--async-offload",
            "2",
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
            "ancestral.py",
            "soft_enhance.py",
        ),
    )
