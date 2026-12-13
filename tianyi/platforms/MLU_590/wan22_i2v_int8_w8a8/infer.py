"""Animate an image with the two Wan2.2 INT8 experts on MLU590."""

import hashlib
import json
from pathlib import Path

from huggingface_hub.constants import HF_HOME
from PIL import Image

from tianyi.models.comfy_video import download_weight, run_image_workflow
from tianyi.models.video_diffusion import write_video
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

MODEL = Path(__file__).resolve().parents[3] / "models/wan22_i2v_int8_w8a8"


def resolve_weight(spec):
    if spec["folder"] != "diffusion_models":
        return download_weight(spec)

    path = Path(HF_HOME) / "wan22-int8-w8a8" / spec["sha256"] / spec["filename"]
    if not path.is_file():
        path = Path(download_weight(spec))
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != spec["sha256"]:
        raise ValueError(f"Unexpected checkpoint hash for {path.name}")
    return path


def load_workflow(config):
    config["custom_nodes"] = "/opt/tianyi/wan-int8/nodes"
    config["server_args"] = ["--reserve-vram", "3", "--disable-dynamic-vram"]
    return config, json.loads((MODEL / "workflow.json").read_text())


def frames(paths):
    for path in sorted(paths):
        with Image.open(path) as image:
            yield image.convert("RGB")


def encode_video(files, output):
    write_video(frames(files), output, fps=8)


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="304",
        prompt_node="301",
        seed_nodes=("400",),
        save_node="403",
        copy_input=True,
        load_workflow=load_workflow,
        resolve_weight=resolve_weight,
        prepare_adapter=prepare_native_server,
        server_module="tianyi.platforms.MLU_590.wan22_i2v_int8_w8a8.server",
        encode=encode_video,
    )
