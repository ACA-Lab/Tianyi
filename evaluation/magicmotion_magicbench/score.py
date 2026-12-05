"""Score reviewed MagicBench trajectory boxes against the source masks."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from evaluation.magicmotion_magicbench.evaluate import ANCHORS, FIXTURES
from evaluation.zip_members import file_hash


def mask_boxes(path):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.uint32)
    height, width = pixels.shape[:2]
    colors = (pixels[:, :, 0] << 16) | (pixels[:, :, 1] << 8) | pixels[:, :, 2]
    boxes = []
    for color in np.unique(colors):
        if color:
            y, x = np.where(colors == color)
            boxes.append(
                [
                    x.min() / width,
                    y.min() / height,
                    (x.max() + 1) / width,
                    (y.max() + 1) / height,
                ]
            )
    return boxes


def box_iou(a, b):
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union


def score(output, annotations):
    cases = json.loads(FIXTURES.read_text())["cases"]
    details = []
    for case in cases:
        case_id = case["id"]
        entry = annotations[case_id]
        video = output / "videos" / f"{case_id}.mp4"
        if file_hash(video) != entry["video_sha256"]:
            raise ValueError(f"{case_id}: annotations belong to a different video")
        masks = list(case["masks"])
        for ordinal in ANCHORS:
            boxes = entry["frames"][str(ordinal)]
            if not isinstance(boxes, list):
                raise ValueError(
                    f"{case_id} frame {ordinal}: review the boxes before scoring"
                )
            for box in boxes:
                if len(box) != 4 or not (
                    0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1
                ):
                    raise ValueError(f"{case_id} frame {ordinal}: invalid box {box}")
            name = masks[ordinal]
            mask = output / name
            if file_hash(mask) != case["masks"][name]:
                raise ValueError(
                    f"{case_id} frame {ordinal}: source mask differs from MagicBench"
                )
            targets = mask_boxes(mask)
            matrix = np.array(
                [[box_iou(target, box) for box in boxes] for target in targets]
            )
            rows, cols = linear_sum_assignment(matrix, maximize=True)
            matches = dict(zip(rows, cols))
            details.append(
                {
                    "id": case_id,
                    "frame": ordinal,
                    "target_boxes": targets,
                    "predicted_boxes": boxes,
                    "ious": [
                        float(matrix[i, matches[i]]) if i in matches else 0.0
                        for i in range(len(targets))
                    ],
                    "extra_predictions": len(boxes) - len(matches),
                }
            )
    values = [value for frame in details for value in frame["ious"]]
    return {
        "metric": "manual_box_iou_trajectory_proxy",
        "value": sum(values) / len(values),
        "case_count": len(cases),
        "target_count": len(values),
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    args = parser.parse_args()
    result = score(args.output_dir, json.loads(args.annotations.read_text()))
    (args.output_dir / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["value"])


if __name__ == "__main__":
    main()
