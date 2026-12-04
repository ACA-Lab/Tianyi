"""Score aligned-guide PCK@0.10 with the archived CPU DWPose detector."""

import json
import os

import cv2
import numpy as np
from dwpose.wholebody import Wholebody

from evaluation.steadydancer_davis.prepare import SAMPLES, pose_weights

CANVAS = (832, 464)
GUIDE_CANVAS = np.array([832, 480])
FRAME_INDICES = range(0, 81, 5)


def score_frame(frame, guide, detector):
    guide_xy = np.array(guide["keypoints_xy_normalized"]) * GUIDE_CANVAS
    guide_xy = (guide_xy + 0.5) * (np.array(CANVAS) / GUIDE_CANVAS) - 0.5
    valid = np.array(guide["valid"], dtype=bool)
    target = guide_xy[valid]
    candidates, scores = detector(frame)
    if not len(target) or not len(candidates):
        return 0, len(target)
    threshold = 0.10 * np.linalg.norm(target.max(axis=0) - target.min(axis=0))
    predicted = np.asarray(candidates[0, :18], dtype=np.float64)
    # Preserve the archive's output-coordinate conversion.
    predicted = (predicted / np.array(CANVAS)) * np.array(CANVAS)
    confident = (scores[0, :18] >= 0.30) & np.isfinite(predicted).all(axis=1)
    distances = np.linalg.norm(target - predicted[valid], axis=1)
    return int(np.count_nonzero(confident[valid] & (distances <= threshold))), len(
        target
    )


def score_clip(directory, detector):
    guide = [
        json.loads(row) for row in (directory / "guide.jsonl").read_text().splitlines()
    ]
    if [row["frame_index"] for row in guide] != list(range(81)):
        raise ValueError(f"{directory.name} requires 81 aligned guides")
    video = cv2.VideoCapture(str(directory / "generated.mp4"))
    rows = []
    try:
        for index in range(81):
            found, frame = video.read()
            if not found or frame.shape[1::-1] != CANVAS:
                raise ValueError(f"{directory.name} frame {index} must be 832×464")
            if index in FRAME_INDICES:
                correct, count = score_frame(frame, guide[index], detector)
                rows.append({"frame": index, "correct": correct, "denominator": count})
        if video.read()[0]:
            raise ValueError(f"{directory.name} exceeds 81 frames")
    finally:
        video.release()
    return rows


def score(work):
    os.environ.update(pose_weights())
    detector = Wholebody(threads=4)
    clips = {
        sequence: score_clip(work / sequence, detector) for sequence, _, _ in SAMPLES
    }
    correct = sum(frame["correct"] for frames in clips.values() for frame in frames)
    denominator = sum(
        frame["denominator"] for frames in clips.values() for frame in frames
    )
    result = {
        "pck_at_0.10_micro": correct / denominator,
        "correct": correct,
        "denominator": denominator,
        "sequences": clips,
    }
    report = json.dumps(result, indent=2)
    (work / "pose_pck.json").write_text(report + "\n")
    print(report)
