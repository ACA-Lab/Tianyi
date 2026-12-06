"""Download the frozen AVSpeech clips and extract aligned V-Kps and audio."""

import hashlib
import json
import subprocess
from pathlib import Path

from huggingface_hub.constants import HF_HOME

FIXTURES = Path(__file__).with_name("fixtures.json")
SHAPE = (512, 512)


def download(row, raw):
    if not raw.exists():
        subprocess.run(
            [
                "/opt/python310/bin/python",
                "-m",
                "yt_dlp",
                "--no-playlist",
                "--force-ipv4",
                "--format",
                "18",
                "--ffmpeg-location",
                "/opt/tianyi/ffmpeg44/bin",
                "--download-sections",
                f"*{row['start']}-{row['end']}",
                "--force-keyframes-at-cuts",
                "--merge-output-format",
                "mp4",
                "--output",
                raw,
                f"https://www.youtube.com/watch?v={row['youtube_id']}",
            ],
            check=True,
        )
    if hashlib.sha256(raw.read_bytes()).hexdigest() != row["raw_sha256"]:
        raise ValueError(
            f"{row['id']}: the downloaded clip differs from the archived AVSpeech input"
        )


def decode(path):
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        ok, frame = capture.read()
        while ok:
            yield frame
            ok, frame = capture.read()
    finally:
        capture.release()


def crop(frame, center, side):
    import cv2

    height, width = frame.shape[:2]
    x0, y0 = (round(coordinate - side / 2) for coordinate in center)
    left, top = max(0, -x0), max(0, -y0)
    right, bottom = max(0, x0 + side - width), max(0, y0 + side - height)
    padded = cv2.copyMakeBorder(frame, top, bottom, left, right, cv2.BORDER_REFLECT_101)
    x, y = x0 + left, y0 + top
    return cv2.resize(
        padded[y : y + side, x : x + side], SHAPE, interpolation=cv2.INTER_CUBIC
    )


def prepare_case(row, raw, prepared, detector):
    import cv2
    import numpy as np
    import torch

    prepared.mkdir(parents=True, exist_ok=True)
    temporary = prepared / "frames.mp4"
    audio = prepared / "audio_16k_mono.wav"
    base = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", raw]
    subprocess.run(
        base
        + [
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
            temporary,
        ],
        check=True,
    )
    subprocess.run(
        base
        + ["-vn", "-t", "1.2", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", audio],
        check=True,
    )
    frames = list(decode(temporary))
    temporary.unlink()
    if len(frames) != 36:
        raise ValueError(f"{row['id']}: expected 36 source frames, found {len(frames)}")

    def box_center(face):
        return (face.bbox[:2] + face.bbox[2:]) / 2

    dimensions = np.array(frames[0].shape[:2][::-1])
    faces = detector.get(frames[0])
    if not faces:
        raise ValueError(f"{row['id']}: no face in the initial frame")
    face = min(
        faces, key=lambda f: np.linalg.norm(box_center(f) / dimensions - row["center"])
    )
    center = box_center(face)
    if np.linalg.norm(center / dimensions - row["center"]) > 0.18:
        raise ValueError(f"{row['id']}: detection disagrees with the annotated speaker")
    side = round(float(max(face.bbox[2:] - face.bbox[:2])) * 4)
    crops = [crop(frame, center, side) for frame in frames]
    previous = np.array([256.0, 256.0])
    keypoints = []
    for index, frame in enumerate(crops):
        faces = detector.get(frame)
        if not faces:
            raise ValueError(f"{row['id']}: no face in cropped frame {index}")
        face = min(faces, key=lambda f: np.linalg.norm(f.kps.mean(axis=0) - previous))
        previous = face.kps.mean(axis=0)
        keypoints.append(face.kps[:3])
    cv2.imwrite(str(prepared / "reference.jpg"), crops[0])
    writer = cv2.VideoWriter(
        str(prepared / "target_facecrop_30fps.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        30.0,
        SHAPE,
    )
    if not writer.isOpened():
        raise OSError(f"{row['id']}: could not create the target video")
    for frame in crops:
        writer.write(frame)
    writer.release()
    torch.save(torch.from_numpy(np.stack(keypoints)), prepared / "kps.pth")


def prepare(output):
    from insightface.app import FaceAnalysis

    from tianyi.models.v_express.infer import face_models

    cases = json.loads(FIXTURES.read_text())
    raw = output / "raw"
    raw.mkdir(exist_ok=True)
    for row in cases:
        download(row, raw / f"{row['id']}.mp4")
    face_root = face_models(Path(HF_HOME) / "v-express")
    detector = FaceAnalysis(
        name="buffalo_l",
        root=str(face_root),
        allowed_modules=["detection"],
        providers=["CPUExecutionProvider"],
    )
    detector.prepare(ctx_id=-1, det_size=SHAPE)
    for row in cases:
        name = row["id"]
        prepare_case(row, raw / f"{name}.mp4", output / "processed" / name, detector)
