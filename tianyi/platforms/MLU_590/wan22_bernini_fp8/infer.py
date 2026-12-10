"""Animate a reference image with the Bernini FP8 experts on MLU590."""

import json
from pathlib import Path

from PIL import Image

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.video_diffusion import write_video
from tianyi.models.wan22_bernini_fp8.infer import resolve_weight

MODEL = Path(__file__).resolve().parents[3] / "models/wan22_bernini_fp8"


def load_workflow(config):
    config["server_args"] = ["--reserve-vram", "3", "--disable-dynamic-vram"]
    return config, json.loads((MODEL / "workflow.json").read_text())


def read_frames(files):
    for path in files:
        with Image.open(path) as image:
            yield image.convert("RGB")


def encode(files, output):
    if len(files) != 17:
        raise ValueError(f"Expected 17 Bernini frames, received {len(files)}")
    write_video(read_frames(files), output, fps=8)


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="14",
        prompt_node="2",
        seed_nodes=("10",),
        save_node="13",
        load_workflow=load_workflow,
        resolve_weight=resolve_weight,
        copy_input=True,
        server_module="tianyi.platforms.MLU_590.wan22_bernini_fp8.server",
        encode=encode,
    )
