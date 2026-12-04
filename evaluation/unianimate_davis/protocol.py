"""Recreate DAVIS pose guides and measure pooled DWPose PCK@0.10."""

import argparse
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image
from run_align_pose import DWposeDetector, draw_pose

from evaluation.davis_video_vae.data import validation_archive

OUTPUT = Path("/outputs")
CHECKPOINT = "ZheWang123/UniAnimate-DiT"
REVISION = "77f855e096ca9b1d62387bfd0c3fb2a9691702cf"
CASES = (
    ("breakdance", "a person is breakdancing"),
    ("dance-twirl", "a person is dancing and twirling"),
    ("parkour", "a person is performing parkour"),
)
NEGATIVE = (
    "细节模糊不清，字幕，作品，画作，画面，静止，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
    "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)
CANVAS = (832, 480)


def pose_detector():
    for key, filename in (
        ("UNIANIMATE_YOLOX", "yolox_l.onnx"),
        ("UNIANIMATE_DWPOSE", "dw-ll_ucoco_384.onnx"),
    ):
        os.environ[key] = hf_hub_download(CHECKPOINT, filename, revision=REVISION)
    return DWposeDetector()


def body_pose(detection):
    xy = np.asarray(detection["bodies"]["candidate"], dtype=np.float64).reshape(20, 2)
    confidence_mask = np.asarray(detection["bodies"]["subset"]).reshape(20) >= 0
    return xy, confidence_mask & (xy >= 0).all(axis=1)


def prepare_sequence(archive, detector, sequence):
    work = OUTPUT / sequence
    pose_dir = work / "pose"
    pose_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"DAVIS/JPEGImages/480p/{sequence}/"
    paths = sorted(
        name
        for name in archive.namelist()
        if name.startswith(prefix) and name.endswith(".jpg")
    )
    guides = []
    for frame in range(81):
        index = round(frame * (len(paths) - 1) / 80)
        with Image.open(io.BytesIO(archive.read(paths[index]))) as image:
            left = (image.width - CANVAS[0]) // 2
            crop = image.convert("RGB").crop((left, 0, left + CANVAS[0], CANVAS[1]))
        data = io.BytesIO()
        crop.save(data, format="JPEG", quality=95)
        if frame == 0:
            (work / "reference.jpg").write_bytes(data.getvalue())
        pixels = cv2.imdecode(
            np.frombuffer(data.getbuffer(), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        detection = detector(pixels)
        guide, _ = draw_pose(detection, H=CANVAS[1], W=CANVAS[0])
        cv2.imwrite(
            str(pose_dir / f"{frame:04d}.jpg"), guide, [cv2.IMWRITE_JPEG_QUALITY, 95]
        )
        xy, valid = body_pose(detection)
        guides.append({"xy": xy.tolist(), "valid": valid.tolist()})
    (work / "guide.json").write_text(json.dumps(guides) + "\n")
    return work


def prepare():
    detector = pose_detector()
    requests = []
    with ZipFile(validation_archive()) as archive:
        for position, (sequence, prompt) in enumerate(CASES):
            work = prepare_sequence(archive, detector, sequence)
            requests.append(
                {
                    "image": str(work / "reference.jpg"),
                    "pose": str(work / "pose"),
                    "prompt": prompt,
                    "negative_prompt": NEGATIVE,
                    "seed": 42 + position,
                    "output": str(work / "generated.mp4"),
                }
            )
    (OUTPUT / "requests.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in requests)
    )


def compare(guide, prediction):
    guide_xy = np.asarray(guide["xy"])
    valid = np.asarray(guide["valid"], dtype=bool)
    target = (guide_xy * CANVAS)[valid]
    if len(target) < 2:
        raise ValueError("Pose guide has fewer than two valid joints")
    radius = 0.10 * np.linalg.norm(target.max(axis=0) - target.min(axis=0))
    output_xy, output_valid = body_pose(prediction)
    distances = np.linalg.norm((output_xy[valid] - guide_xy[valid]) * CANVAS, axis=1)
    return int(np.count_nonzero(output_valid[valid] & (distances <= radius))), len(
        target
    )


def score_sequence(work, detector):
    guides = json.loads((work / "guide.json").read_text())
    video = cv2.VideoCapture(str(work / "generated.mp4"))
    scores = []
    try:
        for i, guide in enumerate(guides):
            ok, frame = video.read()
            if not ok or frame.shape[1::-1] != CANVAS:
                raise ValueError(f"{work.name} frame {i} must be 832×480")
            correct, denominator = compare(guide, detector(frame))
            scores.append({"frame": i, "correct": correct, "denominator": denominator})
        if video.read()[0]:
            raise ValueError(f"{work.name} exceeds the guide frame count")
    finally:
        video.release()
    return scores


def score():
    detector = pose_detector()
    clips = {
        sequence: score_sequence(OUTPUT / sequence, detector) for sequence, _ in CASES
    }
    correct = sum(row["correct"] for rows in clips.values() for row in rows)
    denominator = sum(row["denominator"] for rows in clips.values() for row in rows)
    result = {
        "davis_pose_guide_pck_0_10": correct / denominator,
        "correct": correct,
        "denominator": denominator,
        "sequences": clips,
    }
    report = json.dumps(result, indent=2)
    (OUTPUT / "pose_pck.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    {"prepare": prepare, "score": score}[parser.parse_args().stage]()
