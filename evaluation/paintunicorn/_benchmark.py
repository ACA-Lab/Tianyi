"""Prepare two synchronized RGB camera streams for the 50 perspective-repair requests."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageOps

from evaluation.zip_members import download_member

ROOT = Path(__file__).parent
URL = "https://zenodo.org/records/16317040/files/yuv_unprocessed.zip?download=1"
W, H = 1920, 1080
PROMPT = "高斯泼溅,参考图2的场景图，修复图1的场景图透视并修复空白区域"
# Pillow maps output coordinates back into cam00 using the frozen perspective transform.
HOMOGRAPHY = (
    1.1328543996853515,
    0.08570056924333622,
    -123.7944722719992,
    0.022095368891502317,
    1.165326122277747,
    -58.96812049764113,
    3.2384711084218866e-06,
    8.90729553365642e-05,
)


def read_frame(stream, index):
    frame_bytes = W * H * 3 // 2
    stream.seek(index * frame_bytes)
    raw = np.frombuffer(stream.read(frame_bytes), dtype=np.uint8).astype(np.float32)
    y = 1.164383 * (raw[: W * H].reshape(H, W) - 16.0)
    u, v = (
        np.repeat(
            np.repeat(plane.reshape(H // 2, W // 2) - 128.0, 2, axis=0), 2, axis=1
        )
        for plane in np.split(raw[W * H :], 2)
    )
    rgb = np.stack(
        (y + 1.792741 * v, y - 0.213249 * u - 0.532909 * v, y + 2.112402 * u), axis=-1
    )
    return Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8))


def prepare(count, output):
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    rubric = {
        "text": (ROOT / "rubric.txt").read_text().rstrip("\n"),
        "labels": [
            "Prompt Compliance",
            "Visual Naturalness",
            "Physical & Detail Integrity",
        ],
    }
    (output / "rubrics.json").write_text(json.dumps({"perspective_repair": rubric}))
    specs = json.loads((ROOT / "cameras.json").read_text())
    with requests.Session() as session:
        cameras = [
            download_member(session, URL, name, spec, inputs)
            for name, spec in specs.items()
        ]
    with (
        cameras[0].open("rb") as front,
        cameras[1].open("rb") as side,
        (output / "requests.jsonl").open("w") as requests_file,
    ):
        for index in range(count):
            frame = 3 + 6 * index
            scene = read_frame(front, frame).transform(
                (W, H),
                Image.Transform.PERSPECTIVE,
                HOMOGRAPHY,
                Image.Resampling.BICUBIC,
                fillcolor=(0, 0, 0),
            )
            sid = f"m555-pu-{index + 1:03d}"
            files, hashes = [], {}
            for role, image in (
                ("damaged_scene_view", scene),
                ("reference_scene_view", read_frame(side, frame)),
            ):
                path = inputs / f"{sid}-{role}.png"
                ImageOps.contain(image, (768, 512), Image.Resampling.LANCZOS).save(
                    path, compress_level=3
                )
                files.append(str(path))
                hashes[role] = hashlib.sha256(path.read_bytes()).hexdigest()
            req = {
                "sample_id": sid,
                "edit_type": "perspective_repair",
                "image": files,
                "source_sha256": hashes,
                "seed": 42 + index,
                "prompt": PROMPT,
                "output": str(output / "images" / f"{sid}.png"),
            }
            requests_file.write(json.dumps(req, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
