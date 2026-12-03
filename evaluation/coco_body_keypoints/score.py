"""Convert BODY_18 detections to COCO-17 and run the official OKS evaluator."""

import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# BODY_18 indexes the right eye and ear before the left ones.
COCO_TO_OPENPOSE = (0, 15, 14, 17, 16, 5, 2, 6, 3, 7, 4, 11, 8, 12, 9, 13, 10)
STAT_NAMES = (
    "AP",
    "AP50",
    "AP75",
    "AP_medium",
    "AP_large",
    "AR",
    "AR50",
    "AR75",
    "AR_medium",
    "AR_large",
)


def to_coco(raw, images):
    detections = []
    for record in raw:
        image_id = record["image_id"]
        image = images[image_id]
        candidates = record["candidate"]
        for index, person in enumerate(record["subset"]):
            joints = []
            present = []
            for landmark in COCO_TO_OPENPOSE:
                candidate = int(person[landmark])
                if candidate < 0 or candidate >= len(candidates):
                    joints.extend((0.0, 0.0, 0.0))
                    continue
                x, y, confidence = candidates[candidate][:3]
                keypoint = (
                    float(min(max(x, 0), image["width"] - 1)),
                    float(min(max(y, 0), image["height"] - 1)),
                    float(min(max(confidence, 0), 1)),
                )
                joints.extend(keypoint)
                present.append(keypoint)
            if present:
                xs, ys, scores = zip(*present)
                width = max(1.0, max(xs) - min(xs))
                height = max(1.0, max(ys) - min(ys))
                detections.append(
                    {
                        "image_id": image_id,
                        "category_id": 1,
                        "keypoints": joints,
                        "score": sum(scores) / len(scores),
                        "bbox": [min(xs), min(ys), width, height],
                        "area": width * height,
                        "controlnet_person_index": index,
                    }
                )
    return detections


def score(output):
    ground_truth = COCO(str(output / "annotations.json"))
    raw = json.loads((output / "raw_keypoints.json").read_text())
    if sorted(row["image_id"] for row in raw) != sorted(ground_truth.getImgIds()):
        raise ValueError("Keypoint results must cover each COCO image exactly once")
    detections = to_coco(raw, ground_truth.imgs)
    if not detections:
        raise ValueError("No body keypoints to evaluate")
    (output / "detections.json").write_text(
        json.dumps(detections, separators=(",", ":")) + "\n"
    )
    evaluator = COCOeval(ground_truth, ground_truth.loadRes(detections), "keypoints")
    evaluator.params.imgIds = sorted(ground_truth.getImgIds())
    evaluator.params.catIds = [1]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    result = {
        "image_count": len(raw),
        "detection_count": len(detections),
        "metrics": dict(zip(STAT_NAMES, map(float, evaluator.stats), strict=True)),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    score(Path("/outputs"))
