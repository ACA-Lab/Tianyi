"""Score face-mesh line agreement with a two-pixel tolerance."""

import json
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from controlnet_aux.mediapipe_face import MediapipeFaceDetector
from PIL import Image

from tianyi.models.controlnet_mediapipe_face.face_mesh import render_face


def mask_f1(reference, prediction):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ref_nearby = cv2.dilate(reference.astype(np.uint8), kernel).astype(bool)
    pred_nearby = cv2.dilate(prediction.astype(np.uint8), kernel).astype(bool)
    precision = np.count_nonzero(prediction & ref_nearby) / max(1, prediction.sum())
    recall = np.count_nonzero(reference & pred_nearby) / max(1, reference.sum())
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def face_mask(detector, path):
    with Image.open(path) as image:
        face = render_face(detector, image.convert("RGB"))
    return np.any(np.asarray(face) > 0, axis=2)


def main():
    output = Path("/outputs")
    rows = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    detector = MediapipeFaceDetector()
    scores = []
    for row in rows:
        reference = face_mask(detector, row["image"])
        if not reference.any():
            raise ValueError(
                f"Frozen source face could not be detected: {row['image']}"
            )
        prediction = face_mask(detector, row["output"])
        scores.append(
            {"sample_index": row["sample_index"], "f1": mask_f1(reference, prediction)}
        )
    result = json.dumps(
        {"mean_face_mesh_f1": mean(row["f1"] for row in scores), "samples": scores},
        indent=2,
    )
    (output / "metrics.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
