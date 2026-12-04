"""Score the four finger states under the archived MediaPipe protocol."""

import json
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image

FINGERS = ("index", "middle", "ring", "pinky")


def extended(points):
    palm = np.linalg.norm(points[0] - points[9])
    if palm <= 1e-8:
        raise ValueError("Degenerate wrist-to-middle-MCP distance")
    return (
        np.linalg.norm(points[[8, 12, 16, 20]] - points[[5, 9, 13, 17]], axis=1) / palm
        > 1.5
    )


def box_area(points):
    return float(np.prod(np.ptp(points, axis=0)))


def main():
    root = Path("/outputs")
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path="/opt/tianyi/handpose/hand_landmarker.task"
        ),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=4,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    with (root / "requests.jsonl").open() as file:
        requests = [json.loads(line) for line in file]
    if [request["position"] for request in requests] != list(range(100)):
        raise ValueError("Expected all 100 frozen samples in order")

    rows = []
    with vision.HandLandmarker.create_from_options(options) as detector:
        for request in requests:
            with Image.open(request["output"]) as image:
                rgb = np.asarray(image.convert("RGB"))
            result = detector.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            )
            candidates = [
                np.array([(point.x, point.y) for point in hand], dtype=np.float64)
                for hand in result.hand_landmarks
            ]
            target = extended(np.asarray(request["landmarks"], dtype=np.float64) / 512)
            chosen = max(candidates, key=box_area, default=None)
            predicted = extended(chosen) if chosen is not None else None
            correct = (
                int(np.count_nonzero(target == predicted))
                if predicted is not None
                else 0
            )
            rows.append(
                {
                    "position": request["position"],
                    "seed": request["seed"],
                    "detected_hand_count": len(candidates),
                    "target_states": dict(zip(FINGERS, target.tolist())),
                    "predicted_states": dict(zip(FINGERS, predicted.tolist()))
                    if predicted is not None
                    else None,
                    "correct_finger_states": correct,
                }
            )

    correct = sum(row["correct_finger_states"] for row in rows)
    total = len(FINGERS) * len(rows)
    summary = {
        "finger_state_accuracy": correct / total,
        "correct_finger_states": correct,
        "total_finger_states": total,
        "detection_coverage": sum(row["detected_hand_count"] > 0 for row in rows)
        / len(rows),
        "exact_gesture_rate": sum(
            row["correct_finger_states"] == len(FINGERS) for row in rows
        )
        / len(rows),
        "samples": rows,
    }
    (root / "mediapipe_hand_pose_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
