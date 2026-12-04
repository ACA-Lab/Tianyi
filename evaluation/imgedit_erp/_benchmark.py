"""Project the fixed ImgEdit sources onto green ERP canvases."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from comfyui_pano_suite.core.math import vfov_from_hfov
from comfyui_pano_suite.core.stickers import _compose_sticker_patch
from huggingface_hub import hf_hub_download
from PIL import Image

from evaluation.imgedit._benchmark import DATASET, ROOT, prepare

INSTRUCTION = (
    "Fill the green spaces according to the image. Outpaint as a seamless 360 "
    "equirectangular panorama (2:1). Keep the horizon level. Match left and right edges."
)


def project(image):
    width, height = 2048, 1024
    rgba = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255.0
    canvas = np.zeros((height, width, 3), dtype=np.float32)
    canvas[:, :, 1] = 1
    camera = {
        "yaw_deg": 0.0,
        "pitch_deg": 0.0,
        "rot_deg": 0.0,
        "hFOV_deg": 30.0,
        "vFOV_deg": vfov_from_hfov(30, image.width, image.height),
    }
    _compose_sticker_patch(
        canvas, rgba, camera, width, height, quality="export", coverage=360
    )
    return Image.fromarray(np.rint(canvas * 255).clip(0, 255).astype(np.uint8))


def main(count):
    output = Path("/outputs")
    archive = hf_hub_download(**DATASET, filename="Benchmark.tar")
    ids = json.loads((ROOT / "samples.json").read_text())[:count]
    prepare(archive, output, ids, {"edit_type": "background", "prompt": INSTRUCTION})
    manifest = output / "requests.jsonl"
    requests = [json.loads(line) for line in manifest.read_text().splitlines()]
    for request in requests:
        source = Path(request["image"])
        control = source.with_suffix(".png")
        with Image.open(source) as image:
            project(image).save(control)
        request["image"] = str(control)
        request["source_sha256"] = hashlib.sha256(control.read_bytes()).hexdigest()
    manifest.write_text("".join(json.dumps(request) + "\n" for request in requests))


if __name__ == "__main__":
    main(int(sys.argv[1]))
