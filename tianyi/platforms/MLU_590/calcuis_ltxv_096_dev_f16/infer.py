"""Generate a video with the Calcuis LTXV 0.9.6 Dev F16 workflow on MLU590."""

import json
from pathlib import Path

from PIL import Image

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltxv_webp import encode_rgb_h264
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/calcuis_ltxv_096_dev_f16"


def load_workflow(config):
    config["custom_nodes"] = "/opt/tianyi/ltx096-calcuis/custom_nodes"
    config["server_args"].extend(
        ("--async-offload", "2", "--use-pytorch-cross-attention")
    )
    return config, json.loads((MODEL / "workflow.json").read_text())


def prepare(work, config):
    paths_file = work / "paths.yaml"
    paths = json.loads(paths_file.read_text())
    paths["tianyi"]["vae_gguf"] = "vae"
    paths_file.write_text(json.dumps(paths))
    headless_server(work, config)


def encode(files, output):
    size = (512, 512)
    if len(files) != 65:
        raise ValueError(f"Expected 65 ComfyUI frames, got {len(files)}")

    def frames():
        for path in files:
            with Image.open(path) as frame:
                if frame.size != size:
                    raise ValueError(f"Expected a 512 × 512 frame in {path}")
                yield frame

    encode_rgb_h264(
        frames(),
        output=output,
        size=size,
        fps=24,
        faststart=True,
        ffmpeg="/opt/tianyi/ffmpeg71/bin/ffmpeg",
    )


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "4",
        __doc__,
        prepare_adapter=prepare,
        load_workflow=load_workflow,
        seed_nodes=("7",),
        seed_field="noise_seed",
        save_node="9",
        encode=encode,
    )
