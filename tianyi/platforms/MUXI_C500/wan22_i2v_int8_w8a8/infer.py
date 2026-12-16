"""Animate an image with Wan2.2 INT8 W8A8 on MetaX C500."""

import json
from pathlib import Path

from tianyi.models.comfy_video import download_weight, run_image_workflow
from tianyi.models.wan22_i2v_int8_w8a8 import infer

MODEL_DIR = Path(infer.__file__).parent


def load_workflow(config):
    config["custom_nodes"] = [
        config["custom_nodes"],
        str(Path(__file__).with_name("nodes")),
    ]
    return config, json.loads((MODEL_DIR / "workflow.json").read_text())


def resolve_weight(spec):
    if spec["folder"] == "diffusion_models":
        local = Path("/assets") / spec["filename"]
        if local.is_file():
            return local
    return download_weight(spec)


if __name__ == "__main__":
    run_image_workflow(
        MODEL_DIR,
        __doc__,
        load_workflow=load_workflow,
        image_node="304",
        prompt_node="301",
        seed_nodes=("400",),
        save_node="403",
        resolve=resolve_weight,
        encode=infer.encode_video,
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-INT8-Fast",
            "wan_encoder.py",
        ),
    )
