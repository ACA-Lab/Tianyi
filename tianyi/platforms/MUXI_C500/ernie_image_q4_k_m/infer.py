"""Generate images with ERNIE-Image Q4_K_M on MetaX C500."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ernie_image_q4_k_m import infer

MODEL = Path(infer.__file__).parent


def load_workflow(config):
    config["custom_nodes"] = str(Path(__file__).with_name("nodes"))
    args = config["server_args"]
    args.insert(args.index("ComfyUI-GGUF") + 1, "ernie_prompt.py")
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "raw_prompt",
        __doc__,
        load_workflow=load_workflow,
        prompt_key="value",
        seed_nodes=("70",),
        seed_field="seed",
        save_node="99",
        output_prefix="image",
    )
