"""Edit an RGB reference with QuantStack FLUX.2 Klein 9B KV GGUF on MLU590."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models" / "quantstack_klein_9b_kv_gguf"


def prepare_server(work, config):
    (work / "custom_nodes").mkdir()
    paths = work / "paths.yaml"
    entries = json.loads(paths.read_text())
    entries["tianyi"]["custom_nodes"] += "\n/opt/tianyi/ltx-gguf/custom_nodes"
    paths.write_text(json.dumps(entries))

    config["server_args"].extend(("--base-directory", work))
    headless_server(work, config)


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="5",
        prompt_node="8",
        seed_nodes=("13",),
        save_node="19",
        copy_input=True,
        prepare_adapter=prepare_server,
    )
