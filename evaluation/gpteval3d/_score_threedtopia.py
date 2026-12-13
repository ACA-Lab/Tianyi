"""Read all 48 views from each native 3DTopia preview."""

import json
import math

import cv2
from PIL import Image

from evaluation.gpteval3d.score import OUTPUT, clip_scores
from tianyi.platforms.MLU_590.precision import set_precision


def video_views(directory):
    path = directory / "sample_0_0.mp4"
    reader = cv2.VideoCapture(str(path))
    try:
        for _ in range(48):
            ok, frame = reader.read()
            if not ok or frame.shape[:2] != (128, 128):
                raise ValueError(f"Expected 48 native 128-pixel views in {path}")
            yield Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if reader.read()[0]:
            raise ValueError(f"More than 48 views in {path}")
    finally:
        reader.release()


if __name__ == "__main__":
    set_precision()
    rows = [
        json.loads(line)
        for line in (OUTPUT / "requests.jsonl").read_text().splitlines()
    ]
    results = clip_scores(rows, "mlu:0", video_views)
    value = math.fsum(row["clip_score"] for row in results) / len(results)
    metrics = {"metric": "CLIP score", "value": value, "results": results}
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
