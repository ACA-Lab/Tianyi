"""Generate Wan2.1 T2V 1.3B Q4_0 clips on MetaX C500."""

import json
from pathlib import Path

from tianyi.models.wan21_t2v_1_3b_q4_0 import infer


def load_workflow(config):
    graph = json.loads(Path(infer.__file__).with_name("workflow.json").read_text())
    transformer = graph["1"]
    transformer["class_type"] = "LoaderGGUF"
    transformer["inputs"]["gguf_name"] = transformer["inputs"].pop("unet_name")
    graph["2"]["class_type"] = "ClipLoaderGGUF"

    config["custom_nodes"] = "/opt/tianyi/calcuis-nodes"
    config["server_args"] = (
        "--reserve-vram",
        "4",
        "--disable-cuda-malloc",
        "--disable-smart-memory",
        "--use-pytorch-cross-attention",
        "--front-end-root",
        "/opt/tianyi/comfyui/comfyui_frontend_package/static",
        "--disable-all-custom-nodes",
        "--whitelist-custom-nodes",
        "calcuis-gguf",
    )
    return config, graph


if __name__ == "__main__":
    infer.main(load_workflow=load_workflow)
