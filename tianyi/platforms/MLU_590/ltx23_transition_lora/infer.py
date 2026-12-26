"""Generate a video with the LTX 2.3 Transition LoRA on MLU590."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models" / "ltx23_transition_lora"


def prepare_server(work, config):
    nodes = work / "custom_nodes"
    nodes.mkdir()
    (nodes / "LTXVideo").symlink_to(
        "/opt/ComfyUI-LTX/custom_nodes/LTXVideo", target_is_directory=True
    )
    paths = work / "paths.yaml"
    entries = json.loads(paths.read_text())
    entries["tianyi"]["custom_nodes"] = str(nodes)
    paths.write_text(json.dumps(entries))
    headless_server(work, config)


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "5",
        __doc__,
        prepare_adapter=prepare_server,
        server_module="tianyi.platforms.MLU_590.ltx23_transition_lora.server",
    )
