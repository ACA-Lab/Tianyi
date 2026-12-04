"""Prepare Poly Haven outdoor perspectives and the author's directional light sphere."""

import base64
import hashlib
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import requests
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).parent
WORKFLOW = {
    "repo_id": "eric-venti-seeds/Sun-Direction-Lora-Flux2Klein9B",
    "revision": "d9e7e4e2e82094b17155f5654ac3330f91ae449a",
    "filename": "workflow/Sun_direction_flux_2_klein_9b.json",
}
INSTRUCTION = "Match the sun direction and lighting shown in the reference sphere while preserving the scene."


def perspective_maps(source_width, source_height, *, height=768, width=1024):
    focal = (height / 2) / math.tan(math.radians(60) / 2)
    x = (np.arange(width, dtype=np.float32)[None, :] - (width - 1) / 2) / focal
    y = ((height - 1) / 2 - np.arange(height, dtype=np.float32)[:, None]) / focal
    norm = np.sqrt(1 + x * x + y * y)
    longitude = np.arctan2(x / norm, 1 / norm)
    latitude = np.arcsin(np.clip(y / norm, -1, 1))
    return ((longitude / (2 * np.pi) + 0.5) * source_width).astype(np.float32), (
        (0.5 - latitude / np.pi) * source_height
    ).astype(np.float32)


def perspective(raw, *, crop_height=768, crop_width=1024):
    image = cv2.imread(str(raw), cv2.IMREAD_UNCHANGED)
    rgb = np.maximum(
        np.ascontiguousarray(image[..., :3][..., ::-1], dtype=np.float32), 0
    )
    height, width = rgb.shape[:2]
    view = cv2.remap(
        rgb,
        *perspective_maps(width, height, height=crop_height, width=crop_width),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )
    tone = np.power(np.maximum(view, 0), 1 / 2.4)
    scale = 0.9 / (float(np.percentile(tone[tone > 0], 99)) + 1e-10)
    return Image.fromarray(np.round(np.clip(tone * scale, 0, 1) * 255).astype(np.uint8))


def reference_sphere(path):
    source = json.loads(Path(hf_hub_download(**WORKFLOW)).read_text())
    widget = next(node for node in source["nodes"] if node["id"] == 174)
    data_uri = widget["widgets_values"][3]
    data = base64.b64decode(data_uri.split(",", 1)[1])
    digest = hashlib.sha256(data).hexdigest()
    if digest != "3f2c4d6ef48126341e1f001bd299e25f64d4367153b36c2fa3d6466eaead51f4":
        raise ValueError(
            "The author workflow's light sphere differs from the frozen input"
        )
    path.write_bytes(data)
    return digest


def prepare(count, output):
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    sphere = inputs / "sphere.png"
    ref_sha = reference_sphere(sphere)
    photos = json.loads((ROOT / "photos.json").read_text())[:count]
    rubric = {
        "text": (ROOT / "rubric.txt").read_text(),
        "labels": [
            "Prompt Compliance",
            "Visual Seamlessness",
            "Physical & Detail Fidelity",
        ],
    }
    (output / "rubrics.json").write_text(json.dumps({"adjust": rubric}))
    with (output / "requests.jsonl").open("w") as request_file:
        for position, photo in enumerate(photos):
            name = photo["id"]
            raw = inputs / f"{name}.hdr"
            if not raw.is_file():
                response = requests.get(photo["url"], timeout=90)
                response.raise_for_status()
                if hashlib.sha256(response.content).hexdigest() != photo["hdr_sha256"]:
                    raise ValueError(f"Frozen source HDR differs for {name}")
                raw.write_bytes(response.content)
            path = inputs / f"{name}.png"
            perspective(raw).save(path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != photo["png_sha256"]:
                raise ValueError(f"Frozen perspective differs for {name}")
            sid = f"m000590-sun-{name}"
            req = {
                "sample_id": sid,
                "edit_type": "adjust",
                "prompt": INSTRUCTION,
                "image": [str(path), str(sphere)],
                "source_sha256": {
                    "source_image": photo["png_sha256"],
                    "light_reference": ref_sha,
                },
                "seed": 42 + position,
                "output": str(output / "images" / f"{sid}.png"),
            }
            request_file.write(json.dumps(req) + "\n")


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
