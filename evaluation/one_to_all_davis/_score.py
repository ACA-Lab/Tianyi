"""Score raw One-to-All output frames with the archived WanPose PCK proxy."""

import json

import cv2
import numpy as np
from PIL import Image
from wanpose_utils.pose2d import Pose2d

from evaluation.one_to_all_davis._prepare import (
    HEIGHT,
    OUTPUT,
    WIDTH,
)
from evaluation.one_to_all_davis.evaluate_MLU590 import SAMPLES
from tianyi.models.one_to_all import wanpose_checkpoint
from tianyi.platforms.MLU_590.one_to_all_13b.infer import CONFIG

INDICES = range(0, 41, 4)


def read_frame(path, crop=False):
    with Image.open(path) as image:
        frame = image.convert("RGB")
    if crop:
        width, height = frame.size
        if height / width > HEIGHT / WIDTH:
            crop_width, crop_height = width, int(width * HEIGHT / WIDTH)
        else:
            crop_width, crop_height = int(height * WIDTH / HEIGHT), height
        left = (width - crop_width) / 2
        top = (height - crop_height) / 2
        frame = frame.crop((left, top, left + crop_width, top + crop_height))
        frame = frame.resize((WIDTH, HEIGHT))
    return cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR)


def score_frame(target, predicted):
    target = np.asarray(target["keypoints_body"], dtype=np.float32)[:17]
    predicted = np.asarray(predicted["keypoints_body"], dtype=np.float32)[:17]
    visible = target[:, 2] >= 0.3
    count = int(visible.sum())
    result = {"visible_target_joints": count, "pck_at_0p1_bbox": 0.0}
    if count:
        scale = np.asarray([WIDTH, HEIGHT], dtype=np.float32)
        distance = np.linalg.norm((predicted[:, :2] - target[:, :2]) * scale, axis=1)
        body = target[visible, :2]
        diagonal = float(
            np.linalg.norm(
                np.array(
                    [
                        (body[:, 0].max() - body[:, 0].min()) * float(WIDTH),
                        (body[:, 1].max() - body[:, 1].min()) * float(HEIGHT),
                    ]
                )
            )
        )
        pred_visible = predicted[:, 2] >= 0.3
        hit = visible & pred_visible & (distance <= 0.1 * max(diagonal, 1.0))
        result["pck_at_0p1_bbox"] = float(hit.sum() / count)
        result["matched_target_visible_fraction"] = float(
            (visible & pred_visible).sum() / count
        )
        result["mean_norm_error_bbox"] = float(
            (distance[visible] / max(diagonal, 1.0)).mean()
        )
    result["target_keypoints"] = target.tolist()
    result["predicted_keypoints"] = predicted.tolist()
    return result


def score_clip(estimator, name, suffix):
    originals = OUTPUT / "source_frames" / name
    generated = OUTPUT / "generated" / (name + suffix)
    target = estimator(
        [read_frame(originals / f"{i:05d}.jpg", crop=True) for i in INDICES]
    )
    predicted = estimator(
        [read_frame(generated / f"frame_{i:06d}.png") for i in INDICES]
    )
    frames = [
        {"frame": index, **score_frame(reference, output)}
        for index, reference, output in zip(INDICES, target, predicted, strict=True)
    ]
    valid = [row["pck_at_0p1_bbox"] for row in frames if row["visible_target_joints"]]
    return {
        "sample_id": name,
        "pck_at_0p1_bbox_mean": float(np.mean(valid)) if valid else 0.0,
        "per_frame": frames,
    }


def main():
    checkpoint = wanpose_checkpoint()
    estimator = Pose2d(
        checkpoint=str(checkpoint / "pose2d/vitpose_h_wholebody.onnx"),
        detector_checkpoint=str(checkpoint / "det/yolov10m.onnx"),
        device="cpu",
    )
    model = json.loads(CONFIG.read_text())
    suffix = f"_ref_{model['image_guidance']}_pose_{model['pose_guidance']}"
    cases = [score_clip(estimator, row["name"], suffix) for row in SAMPLES["samples"]]
    scores = [row["pck_at_0p1_bbox_mean"] for row in cases]
    result = {
        "metric": "WanPose estimated-control body PCK@0.1 bbox proxy",
        "num_cases_scored": len(cases),
        "overall_pck_at_0p1_bbox_mean": float(np.mean(scores)),
        "per_case_pck_std_sample": float(np.std(scores, ddof=1)),
        "cases": cases,
    }
    (OUTPUT / "scores.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
