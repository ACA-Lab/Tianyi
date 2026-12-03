"""Prepare the real MIT illuminations and their frozen grayscale lighting maps."""

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import requests
from huggingface_hub import hf_hub_download
from PIL import Image

from evaluation.zip_members import download_member

ROOT = Path(__file__).parent
HDR_URL = "https://data.csail.mit.edu/multilum/multi_illumination_test_mip2_exr.zip"
ALBEDO = {
    "repo_id": "anhquancao/StableMTL",
    "revision": "32614b8e49c187d2273ccc5e80181b138319965c",
    "filename": "midi_test_albedo.zip",
}


def rgb_exr(data):
    pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    return pixels[:, :, ::-1]


def tonemap(hdr, white_balance, scale):
    return (scale * (hdr * np.asarray(white_balance))).clip(0, 1)


def input_images(row, subject, target, albedo):
    subject = tonemap(subject, row["source_white_balance"], row["source_scale"])
    target = tonemap(target, row["target_white_balance"], row["target_scale"])
    shading = target / np.maximum(albedo, 1e-4)
    gray = (
        0.30 * shading[:, :, 0] + 0.59 * shading[:, :, 1] + 0.11 * shading[:, :, 2]
    ).astype(np.float32)
    lighting = np.repeat((gray / row["shading_p99"]).clip(0, 1)[:, :, None], 3, axis=2)
    return np.power(subject, 1 / 2.2), lighting


def prepare(count, output):
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    members = json.loads((ROOT / "hdr_members.json").read_text())
    fixtures = json.loads((ROOT / "fixtures.json").read_text())[:count]
    rubric = {
        "text": (ROOT / "rubric.txt").read_text(),
        "labels": [
            "Prompt Compliance",
            "Visual Naturalness",
            "Physical & Detail Integrity",
        ],
    }
    (output / "rubrics.json").write_text(json.dumps({"relighting": rubric}))
    with (
        requests.Session() as session,
        zipfile.ZipFile(hf_hub_download(**ALBEDO)) as albedos,
        (output / "requests.jsonl").open("w") as requests_file,
    ):
        for position, row in enumerate(fixtures, 1):
            captures = []
            for role in ("source", "target"):
                name = row[role]
                capture = download_member(
                    session, HDR_URL, name, members[name], inputs / "hdr"
                )
                captures.append(rgb_exr(capture.read_bytes()))
            albedo = rgb_exr(albedos.read(f"{row['scene']}/albedo.exr"))
            sid = f"imgedit-m547-mid-{position:03d}"
            paths = []
            for role, pixels in zip(
                ("subject", "lighting_reference"),
                input_images(row, *captures, albedo),
                strict=True,
            ):
                path = inputs / f"{sid}_{role}.png"
                Image.fromarray(
                    np.round(pixels.clip(0, 1) * 255).astype(np.uint8)
                ).save(path)
                if (
                    hashlib.sha256(path.read_bytes()).hexdigest()
                    != row["source_sha256"][role]
                ):
                    raise ValueError(f"Frozen {role} image differs for {sid}")
                paths.append(str(path))
            request = {
                "sample_id": sid,
                "edit_type": "relighting",
                "prompt": row["prompt"],
                "image": paths,
                "source_sha256": row["source_sha256"],
                "seed": 41 + position,
                "output": str(output / "images" / f"{sid}.png"),
            }
            requests_file.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
