"""Score ranked face detections using VOC all-points AP."""

from math import fsum
from operator import itemgetter


def iou(first, second):
    overlap = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0, min(first[3], second[3]) - max(first[1], second[1])
    )
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    return overlap / max(first_area + second_area - overlap, 1e-12)


def score(annotations, predictions, iou_threshold=0.5, confidence=0.7):
    ground_truth = {row["image_id"]: row["boxes_xyxy"] for row in annotations}
    detected = {row["image_id"]: row["detections"] for row in predictions}
    if len(detected) != len(predictions) or detected.keys() != ground_truth.keys():
        raise ValueError("Predictions must cover each evaluation image exactly once")

    ranked = [
        (detection["score"], image_id, index, detection["box_xyxy"])
        for image_id, detections in detected.items()
        for index, detection in enumerate(detections)
    ]
    ranked.sort(key=lambda row: (-row[0], row[1], row[2]))
    matched = {image_id: set() for image_id in ground_truth}
    positives = sum(map(len, ground_truth.values()))
    precision = [0.0]
    recall = [0.0]
    true_positives = 0
    operating_tp = operating_fp = 0
    for rank, (probability, image_id, _, box) in enumerate(ranked, start=1):
        overlaps = enumerate(iou(box, target) for target in ground_truth[image_id])
        best, overlap = max(overlaps, key=itemgetter(1))
        hit = overlap >= iou_threshold and best not in matched[image_id]
        if hit:
            matched[image_id].add(best)
            true_positives += 1
        precision.append(true_positives / rank)
        recall.append(true_positives / positives)
        if probability >= confidence:
            operating_tp += hit
            operating_fp += not hit

    precision.append(0.0)
    recall.append(1.0)
    for index in range(len(precision) - 2, -1, -1):
        precision[index] = max(precision[index], precision[index + 1])
    ap = fsum(
        (current - previous) * value
        for previous, current, value in zip(recall, recall[1:], precision[1:])
    )
    operating_precision = operating_tp / max(operating_tp + operating_fp, 1)
    operating_recall = operating_tp / positives
    return {
        "samples": len(ground_truth),
        "valid_ground_truth_faces": positives,
        "sampled_ap_iou50": ap,
        "operating_confidence_threshold": confidence,
        "precision_at_operating_threshold": operating_precision,
        "recall_at_operating_threshold": operating_recall,
        "f1_at_operating_threshold": 2
        * operating_precision
        * operating_recall
        / max(operating_precision + operating_recall, 1e-12),
    }
