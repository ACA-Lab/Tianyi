"""Edit an image with Qwen-Image-Edit-2511 SDNQ on MLU590."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/qwen_image_edit_2511_sdnq"


def prepare_nodes(work, config):
    paths_file = work / "paths.yaml"
    paths = json.loads(paths_file.read_text())
    paths["tianyi"]["custom_nodes"] = "/opt/tianyi/sdnq/custom_nodes"
    paths_file.write_text(json.dumps(paths))
    config["server_args"].extend(("--base-directory", work))
    headless_server(work, config)


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="4",
        prompt_node="6",
        prompt_key="prompt",
        seed_nodes=("11",),
        seed_field="seed",
        save_node="13",
        prepare_adapter=prepare_nodes,
    )
