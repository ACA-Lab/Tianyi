"""Build the DAVIS-2017 clips and the author-aligned positive and negative poses."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

from huggingface_hub import hf_hub_download
from PIL import Image

from evaluation.davis_video_vae.data import validation_archive

SAMPLES = (
    ("breakdance", 42, "A person is breakdancing."),
    ("dance-twirl", 43, "A person is dancing and twirling."),
    ("parkour", 44, "A person is performing parkour."),
)
DETECTOR_MODEL = "ZheWang123/UniAnimate-DiT"
DETECTOR_REVISION = "77f855e096ca9b1d62387bfd0c3fb2a9691702cf"


def pose_weights():
    return {
        key: hf_hub_download(DETECTOR_MODEL, filename, revision=DETECTOR_REVISION)
        for key, filename in (
            ("STEADYDANCER_YOLOX", "yolox_l.onnx"),
            ("STEADYDANCER_DWPOSE", "dw-ll_ucoco_384.onnx"),
        )
    }


def prepare_frames(source, sequence, frames):
    prefix = f"DAVIS/JPEGImages/480p/{sequence}/"
    members = sorted(
        name
        for name in source.namelist()
        if name.startswith(prefix) and name.endswith(".jpg")
    )
    frames.mkdir(parents=True, exist_ok=True)
    for position in range(81):
        index = round(position * (len(members) - 1) / 80)
        with Image.open(io.BytesIO(source.read(members[index]))) as image:
            left = (image.width - 832) // 2
            image.convert("RGB").crop((left, 0, left + 832, 480)).save(
                frames / f"{position:04d}.png"
            )


def align(reference, driving, directory, seed, weights):
    preprocess = Path(os.environ["STEADYDANCER_SOURCE"]) / "preprocess"
    for kind, script, option in (
        (
            "positive",
            "pose_align.py",
            {"STEADYDANCER_POSE_JSONL": str(directory / "guide.jsonl")},
        ),
        (
            "negative",
            "pose_align_withdiffaug.py",
            {"STEADYDANCER_POSE_SEED": str(seed)},
        ),
    ):
        pose_video = directory / f"{kind}.mp4"
        subprocess.run(
            [
                sys.executable,
                preprocess / script,
                "--detect_resolution",
                "1024",
                "--image_resolution",
                "720",
                "--align_frame",
                "0",
                "--max_frame",
                "81",
                "--imgfn_refer",
                reference,
                "--vidfn",
                driving,
                "--outfn_align_pose_video",
                pose_video,
                "--outfn",
                directory / f"{kind}_visualization.mp4",
            ],
            env={**os.environ, **weights, **option},
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                preprocess / "dump_video_images.py",
                pose_video,
                directory / kind,
            ],
            check=True,
        )


def prepare(work):
    weights = pose_weights()
    rows = []
    with ZipFile(validation_archive()) as archive:
        for sequence, seed, prompt in SAMPLES:
            directory = work / sequence
            frames = directory / "frames"
            prepare_frames(archive, sequence, frames)
            reference = frames / "0000.png"
            driving = directory / "driving.mkv"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-framerate",
                    "16",
                    "-i",
                    frames / "%04d.png",
                    "-frames:v",
                    "81",
                    "-c:v",
                    "ffv1",
                    "-level",
                    "3",
                    "-pix_fmt",
                    "bgr0",
                    driving,
                ],
                check=True,
            )
            align(reference, driving, directory, seed, weights)
            rows.append(
                {
                    "image": str(reference),
                    "prompt": prompt,
                    "seed": seed,
                    "positive": str(directory / "positive"),
                    "negative": str(directory / "negative"),
                    "output": str(directory / "generated.mp4"),
                }
            )
    (work / "samples.json").write_text(json.dumps(rows, indent=2) + "\n")
