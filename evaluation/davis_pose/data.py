"""Extract DWPose control maps from 33-frame windows of DAVIS validation videos."""

import io
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from custom_controlnet_aux.dwpose import DwposeDetector, Wholebody
from huggingface_hub import hf_hub_download
from PIL import Image

from evaluation.davis_video_vae.data import validation_archive


def load_detector(*, num_threads=4):
    torch.set_num_threads(num_threads)
    cv2.setNumThreads(1)
    yolo = hf_hub_download(
        "yzd-v/DWPose",
        "yolox_l.onnx",
        revision="1a7144101628d69ee7a3768d1ee3a094070dc388",
    )
    pose = hf_hub_download(
        "hr16/DWPose-TorchScript-BatchSize5",
        "dw-ll_ucoco_384_bs5.torchscript.pt",
        revision="359d662a9b33b73f6d0f21732baf8845f17bb4be",
    )
    return DwposeDetector(Wholebody(yolo, pose, torchscript_device="cpu"))


@torch.inference_mode()
def estimate(detector, rgb):
    return detector(
        rgb,
        detect_resolution=512,
        include_body=True,
        include_hand=True,
        include_face=True,
        image_and_json=True,
        output_type="np",
        xinsr_stick_scaling=False,
    )


def source_frame(archive, sequence, number):
    member = f"DAVIS/JPEGImages/480p/{sequence}/{number:05d}.jpg"
    with Image.open(io.BytesIO(archive.read(member))) as image:
        rgb = image.convert("RGB")
    rgb.thumbnail((512, 512), Image.Resampling.LANCZOS)
    return rgb


def prepare_cases(detector, output):
    windows = json.loads(Path(__file__).with_name("windows.json").read_text())
    cases = []
    with ZipFile(validation_archive()) as archive:
        for i, row in enumerate(windows):
            sequence, start = row["sequence"], row["start"]
            name = f"{i:02d}-{sequence}-{start:03d}"
            guides, points = (output / group / name for group in ("poses", "keypoints"))
            guides.mkdir(parents=True, exist_ok=True)
            points.mkdir(parents=True, exist_ok=True)
            for offset in range(33):
                rgb = source_frame(archive, sequence, start + offset)
                pose, skeleton = estimate(detector, np.asarray(rgb))
                Image.fromarray(pose).save(guides / f"{offset:03d}.png")
                (points / f"{offset:03d}.json").write_text(json.dumps(skeleton))
            cases.append(
                {
                    "poses": guides,
                    "keypoints": points,
                    "source_size": rgb.size,
                    "prompt": row["prompt"],
                    "seed": 1121 + i,
                    "output": output / f"{name}.mp4",
                }
            )
    return cases
