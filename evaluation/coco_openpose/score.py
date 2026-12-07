"""Score generated people with Detectron2 and the prepared COCO keypoints."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

CHECKPOINT = "COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml"
WEIGHTS_SHA256 = "48cc65c6f9ff63dabe64bf6082eb257d8515b42b31f0e44ff43cf9470f5107e4"
SIGMAS = (
    np.array(
        [
            0.26,
            0.25,
            0.25,
            0.35,
            0.35,
            0.79,
            0.79,
            0.72,
            0.72,
            0.62,
            0.62,
            1.07,
            1.07,
            0.87,
            0.87,
            0.89,
            0.89,
        ]
    )
    / 10
)


def score_pose(reference, predictions):
    points = np.asarray([point or (0, 0) for point in reference["keypoints"]])
    visibility = np.asarray(reference["visibility"])
    labeled, visible = visibility > 0, visibility == 2
    result = {
        "oks": 0.0,
        "pck_01_hits": 0,
        "pck_02_hits": 0,
        "visible_joints": int(visible.sum()),
    }
    if len(predictions) == 0:
        return result
    distance_sq = np.sum((predictions[:, :, :2] - points) ** 2, axis=2)
    denominator = 2 * (2 * SIGMAS) ** 2 * reference["instance_area"] + 1e-10
    oks = np.exp(-distance_sq[:, labeled] / denominator[labeled]).mean(axis=1)
    index = int(np.argmax(oks))
    distance = np.sqrt(distance_sq[index])
    scale = np.sqrt(reference["bbox_area"])
    known = visible & (predictions[index, :, 2] >= 0.05)
    return {
        "oks": float(oks[index]),
        "pck_01_hits": int(np.sum(known & (distance <= 0.1 * scale))),
        "pck_02_hits": int(np.sum(known & (distance <= 0.2 * scale))),
        "visible_joints": result["visible_joints"],
        "matched_detection_index": index,
    }


def summarize(rows):
    joints = sum(row["visible_joints"] for row in rows)
    return {
        "samples": len(rows),
        "mean_oks": mean(row["oks"] for row in rows),
        "pck_01": sum(row["pck_01_hits"] for row in rows) / joints,
        "pck_02": sum(row["pck_02_hits"] for row in rows) / joints,
        "person_detection_coverage": mean(
            "matched_detection_index" in row for row in rows
        ),
    }


def main():
    import cv2
    import torch
    from detectron2 import model_zoo
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    args = parser.parse_args()
    cache = Path(torch.hub.get_dir()) / "checkpoints" / "keypoint_rcnn_R_50_FPN_3x.pkl"
    if not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            model_zoo.get_checkpoint_url(CHECKPOINT), cache, hash_prefix=WEIGHTS_SHA256
        )
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(CHECKPOINT))
    cfg.MODEL.WEIGHTS = str(cache)
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
    cfg.MODEL.DEVICE = args.device
    predict = DefaultPredictor(cfg)

    output = Path("/outputs")
    refs = json.loads((output / "references.json").read_text())
    rows = []
    for index, reference in enumerate(refs):
        image = cv2.imread(str(output / "generated" / f"{index:03d}.png"))
        instances = predict(image)["instances"].to("cpu")
        people = (instances.pred_classes == 0) & (instances.scores >= 0.5)
        predictions = instances.pred_keypoints[people].numpy()
        row = score_pose(reference, predictions)
        rows.append(
            {
                "image_id": reference["image_id"],
                "annotation_id": reference["annotation_id"],
                "predictions": predictions.tolist(),
                **row,
            }
        )
    (output / "per_sample.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    metrics = summarize(rows)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics)


if __name__ == "__main__":
    main()
