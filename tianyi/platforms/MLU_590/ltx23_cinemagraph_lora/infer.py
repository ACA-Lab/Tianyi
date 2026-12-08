"""Animate a reference image with the LTX-2.3 Cinemagraph LoRA on MLU590."""

import json
import shutil
from pathlib import Path

from tianyi.models.ltx23_cinemagraph_lora import infer
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

KJ_NODES = Path("/opt/tianyi/ltx097-controls/KJNodes")
VHS_NODES = Path("/opt/tianyi/ltx-distilled-gguf/custom_nodes/VideoHelperSuite")


def load_workflow(config):
    config.pop("custom_nodes")
    model = Path(infer.__file__).with_name("workflow.json")
    return config, json.loads(model.read_text())


def prepare_server(work, config):
    nodes = work / "custom_nodes"
    kj = nodes / "KJNodes"
    kj.mkdir(parents=True)
    for directory in ("nodes", "utility"):
        (kj / directory).symlink_to(KJ_NODES / directory, target_is_directory=True)
    shutil.copyfile(Path(__file__).with_name("kj_nodes.py"), kj / "__init__.py")
    (nodes / "VideoHelperSuite").symlink_to(VHS_NODES, target_is_directory=True)
    (nodes / "LTXVideo").symlink_to(
        Path("/opt/ComfyUI-LTX/custom_nodes/LTXVideo"), target_is_directory=True
    )
    headless_server(work, config)
    config["server_args"].extend(
        (
            "--base-directory",
            work,
            "--disable-dynamic-vram",
            "--bf16-unet",
            "--async-offload",
            "2",
            "--use-pytorch-cross-attention",
            "--disable-triton-backend",
        )
    )


if __name__ == "__main__":
    infer.main(prepare_server, load_workflow=load_workflow)
