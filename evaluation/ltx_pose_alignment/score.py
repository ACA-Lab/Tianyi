"""Measure COCO-18 pose alignment against the author's control keypoints."""

import json
from pathlib import Path

import cv2
import numpy as np

THRESHOLDS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)
SIZE = (576, 320)
FRAME_COUNT = 33


def area(points):
    return float(np.prod(points.max(axis=0) - points.min(axis=0)))


def source_pose(record, size):
    people = [
        np.asarray(person["pose_keypoints_2d"], dtype=np.float64).reshape(18, 3)
        for person in record["people"]
    ]
    eligible = [pose for pose in people if np.count_nonzero(pose[:, 2] > 0.3) >= 4]
    target = max(eligible, key=lambda pose: area(pose[pose[:, 2] > 0.3, :2])).copy()
    target[:, 0] *= size[0] / record["canvas_width"]
    target[:, 1] *= size[1] / record["canvas_height"]
    return target


def detected_pose(candidates, people):
    largest, largest_area = None, -1.0
    for person in people:
        indices = person[:18].astype(int)
        visible = indices[indices >= 0]
        if len(visible) < 4:
            continue
        bbox_area = area(candidates[visible, :2])
        if bbox_area > largest_area:
            largest, largest_area = indices, bbox_area

    pose = np.full((18, 3), np.nan)
    if largest is not None:
        present = (largest >= 0) & (largest < len(candidates))
        pose[present] = candidates[largest[present], :3]
    return pose


def compare(target, predicted):
    visible = target[:, 2] > 0.3
    present = np.isfinite(predicted[:, :2]).all(axis=1) & (predicted[:, 2] >= 0.05)
    matched = visible & present
    joints = target[visible, :2]
    diagonal = max(float(np.linalg.norm(joints.max(axis=0) - joints.min(axis=0))), 1.0)
    errors = (
        np.linalg.norm(predicted[matched, :2] - target[matched, :2], axis=1) / diagonal
    )
    return int(visible.sum()), errors


def summarize(records):
    expected = sum(count for count, _ in records)
    errors = np.concatenate([errors for _, errors in records])
    curve = {str(t): float(np.sum(errors <= t) / expected) for t in THRESHOLDS}
    return {
        "score": curve["0.1"],
        "pck": curve,
        "visible_source_joints": expected,
        "matched_joints": len(errors),
        "matched_error_mean": float(np.mean(errors)) if len(errors) else None,
        "matched_error_median": float(np.median(errors)) if len(errors) else None,
    }


def score(output, detector=None):
    if detector is None:
        from tianyi.models.annotators_openpose.infer import load_detector

        detector = load_detector()
    video = output / "generated.mp4"
    records = []
    capture = cv2.VideoCapture(str(video))
    try:
        properties = (
            cv2.CAP_PROP_FRAME_WIDTH,
            cv2.CAP_PROP_FRAME_HEIGHT,
            cv2.CAP_PROP_FRAME_COUNT,
        )
        shape = tuple(int(capture.get(prop)) for prop in properties)
        if shape != (*SIZE, FRAME_COUNT):
            raise ValueError(f"Expected {FRAME_COUNT} frames at {SIZE}: {shape}")
        for frame in range(FRAME_COUNT):
            ok, bgr = capture.read()
            if not ok:
                raise ValueError(f"Could not decode frame {frame} of {video}")
            source = json.loads(
                (output / "guide" / f"keypoints_{frame:03d}.json").read_text()
            )
            target = source_pose(source, SIZE)
            candidates, people = detector(bgr)
            records.append(compare(target, detected_pose(candidates, people)))
    finally:
        capture.release()

    result = summarize(records)
    result["frames"] = [
        {
            "frame": i,
            "visible_source_joints": count,
            "matched_normalized_errors": errors.tolist(),
        }
        for i, (count, errors) in enumerate(records)
    ]
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["score"])


if __name__ == "__main__":
    score(Path("/outputs"))
