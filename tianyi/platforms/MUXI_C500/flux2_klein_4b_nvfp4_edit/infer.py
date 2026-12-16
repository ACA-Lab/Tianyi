"""Edit a reference image with FLUX.2 Klein 4B NVFP4 on MetaX C500."""

import json
from pathlib import Path

from tianyi.models.flux2_klein_4b_nvfp4_edit import infer

MODEL = Path(infer.__file__).parent


def load_workflow(config):
    graph = json.loads((MODEL / "workflow.json").read_text())
    config["custom_nodes"] = str(Path(__file__).resolve().parent)
    graph["54"]["class_type"] = "KleinVAEEncodeC500"
    return config, graph


if __name__ == "__main__":
    infer.run_image_workflow(
        MODEL,
        __doc__,
        image_node="56",
        load_workflow=load_workflow,
        prompt_node="6",
        seed_nodes=("25",),
        save_node="9",
        copy_input=True,
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "klein_vae.py",
        ),
    )
