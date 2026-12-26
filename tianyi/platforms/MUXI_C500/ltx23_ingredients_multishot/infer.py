"""Generate a multishot LTX-2.3 video from a reference sheet on MetaX C500."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltx23_ingredients_multishot import infer

MODEL = Path(infer.__file__).parent


def load_workflow(config):
    graph = json.loads((MODEL / "workflow.json").read_text())
    graph["5"]["class_type"] = "IngredientsPositiveEncode"
    config["custom_nodes"] = [
        config["custom_nodes"],
        str(Path(__file__).with_name("nodes")),
    ]
    return config, graph


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="24",
        prompt_node="5",
        load_workflow=load_workflow,
        prepare_image=infer.pad_reference,
    )
