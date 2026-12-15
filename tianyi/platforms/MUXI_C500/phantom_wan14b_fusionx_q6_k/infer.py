"""Generate a Phantom Wan FusionX video from a single reference image on C500."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parents[2] / "models" / HERE.name


def load_workflow(config):
    config["custom_nodes"] = str(HERE / "nodes")
    graph = json.loads((MODEL_DIR / "workflow.json").read_text())
    graph["4"]["class_type"] = "PhantomReference"
    return config, graph


if __name__ == "__main__":
    run_image_to_video(
        MODEL_DIR,
        __doc__,
        load_workflow=load_workflow,
        image_node="4",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="18",
        copy_input=True,
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
            "phantom.py",
        ),
    )
