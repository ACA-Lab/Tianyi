"""Prepare the fixed 1.2-second AVSpeech clips and track the annotated speaker."""

import csv
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from insightface.app import FaceAnalysis

from tianyi.platforms.MLU_590.v_express.weights import face_models

ROOT = Path("/outputs")
FILES = ("reference.jpg", "audio_16k_mono.wav", "kps.pth", "target_facecrop_30fps.mp4")


def download(clip, row):
    clip.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=clip.parent) as temp:
        dest = Path(temp) / clip.name
        subprocess.run(
            [
                sys.executable,
                "-m",
                "yt_dlp",
                "--no-playlist",
                "--format",
                "best[height<=720][ext=mp4]/best[height<=720]/best",
                "--download-sections",
                f"*{row['start']}-{row['end']}",
                "--force-keyframes-at-cuts",
                "--merge-output-format",
                "mp4",
                "--output",
                str(dest),
                f"https://www.youtube.com/watch?v={row['youtube_id']}",
            ],
            check=True,
        )
        dest.replace(clip)


def face_box(detector, frame, point):
    height, width = frame.shape[:2]
    faces = detector.get(frame)
    if not faces:
        raise ValueError("No face in the first frame")

    def distance(face):
        x, y, right, bottom = face.bbox
        return np.hypot(
            float(x + right) / (2 * width) - point[0],
            float(y + bottom) / (2 * height) - point[1],
        )

    speaker = min(faces, key=distance)
    if distance(speaker) > 0.18:
        raise ValueError("No face near the annotated speaker")
    x, y, right, bottom = speaker.bbox
    side = round(4 * float(max(right - x, bottom - y)))
    left = round(float(x + right) / 2 - side / 2)
    top = round(float(y + bottom) / 2 - side / 2)
    return left, top, side


def crop(frame, left, top, side):
    height, width = frame.shape[:2]
    padded = cv2.copyMakeBorder(
        frame,
        max(-top, 0),
        max(top + side - height, 0),
        max(-left, 0),
        max(left + side - width, 0),
        cv2.BORDER_REFLECT_101,
    )
    x, y = max(left, 0), max(top, 0)
    square = padded[y : y + side, x : x + side]
    return cv2.resize(square, (512, 512), interpolation=cv2.INTER_CUBIC)


def track(detector, video, point, dest):
    reader = cv2.VideoCapture(str(video))
    target = dest / "target_facecrop_30fps.mp4"
    writer = cv2.VideoWriter(
        str(target), cv2.VideoWriter_fourcc(*"mp4v"), 30, (512, 512)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot write {target}")
    keypoints = []
    center = np.array([256.0, 256.0])
    try:
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            if not keypoints:
                box = face_box(detector, frame, point)
            image = crop(frame, *box)
            faces = detector.get(image)
            if not faces:
                raise ValueError(f"No face in {dest.name} frame {len(keypoints)}")
            face = min(faces, key=lambda f: np.linalg.norm(f.kps.mean(axis=0) - center))
            center = face.kps.mean(axis=0)
            if not keypoints:
                cv2.imwrite(str(dest / "reference.jpg"), image)
            keypoints.append(face.kps[:3].astype(np.float32))
            writer.write(image)
    finally:
        reader.release()
        writer.release()
    if len(keypoints) != 36 or not np.isfinite(keypoints).all():
        raise ValueError(f"Expected 36 sets of keypoints in {dest.name}")
    torch.save(torch.from_numpy(np.stack(keypoints)), dest / "kps.pth")


def prepare(detector, clip, point, dest):
    dest.mkdir(exist_ok=True, parents=True)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(clip)]
    audio = dest / "audio_16k_mono.wav"
    subprocess.run(
        [
            *command,
            "-vn",
            "-t",
            "1.2",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(audio),
        ],
        check=True,
    )
    with TemporaryDirectory() as temp:
        video = Path(temp) / "frames.mp4"
        subprocess.run(
            [
                *command,
                "-vf",
                "fps=30,trim=duration=1.2,setpts=PTS-STARTPTS",
                "-an",
                "-t",
                "1.2",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(video),
            ],
            check=True,
        )
        track(detector, video, point, dest)


def main():
    with Path(__file__).with_name("segments.csv").open() as file:
        rows = list(csv.DictReader(file))
    detector = None
    for index, row in enumerate(rows, 1):
        name = f"AVS{index:02d}"
        dest = ROOT / "inputs" / name
        if all((dest / file).is_file() for file in FILES):
            continue
        if detector is None:
            source = hf_hub_download(
                "bbrothers/avspeech-metadata",
                "avspeech_test.csv",
                repo_type="dataset",
                revision="c51a0db620e40bb0552c0d3fc1f13d68e93e5f95",
            )
            with open(source) as file:
                test = list(csv.reader(file))
            detector = FaceAnalysis(
                name="buffalo_l",
                root=face_models(),
                allowed_modules=["detection"],
                providers=["CPUExecutionProvider"],
            )
            detector.prepare(ctx_id=-1, det_size=(512, 512))
        video_id, _, _, x, y = test[int(row["source_row"])]
        if video_id != row["youtube_id"]:
            raise ValueError(f"AVSpeech annotation mismatch for {name}")
        clip = ROOT / "raw" / f"{name}.mp4"
        if not clip.is_file():
            download(clip, row)
        prepare(detector, clip, (float(x), float(y)), dest)


if __name__ == "__main__":
    main()
