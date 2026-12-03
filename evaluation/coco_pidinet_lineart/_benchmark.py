"""Prepare PiDiNet conditions and score agreement with generated edges."""

import argparse
import json
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from tianyi_pidinet.pidi import PidiNetDetector

from evaluation.geneval.coco_references import make_reference

FIXTURES = Path(__file__).resolve().parents[1] / "geneval/coco_val2014.jsonl"
TOLERANCE = 8


def load_detector():
    weights = Path(
        hf_hub_download(
            "lllyasviel/Annotators",
            filename="table5_pidinet.pth",
            revision="982e7edaec38759d914a963c48c4726685de7d96",
        )
    )
    return PidiNetDetector.from_pretrained(
        str(weights.parent), filename=weights.name, local_files_only=True
    ).to("cuda:0")


@torch.inference_mode()
def detect(detector, image):
    return detector(
        image,
        detect_resolution=1024,
        image_resolution=1024,
        apply_filter=True,
        output_type="pil",
    )


def prepare(output, detector):
    conditions = output / "conditions"
    conditions.mkdir(exist_ok=True)
    requests = []
    for position, line in enumerate(FIXTURES.read_text().splitlines()):
        reference = json.loads(line)
        photo = make_reference(reference["sources"])
        name = f"{position:03d}.png"
        edge = detect(detector, photo).convert("RGB")
        edge.save(conditions / name)
        requests.append(
            {
                "image": f"/outputs/conditions/{name}",
                "prompt": reference["prompt"],
                "seed": 42 + position,
                "output": f"/outputs/generated/{name}",
            }
        )
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in requests)
    )


def edges_near(edges):
    return (
        cv2.distanceTransform(
            (~edges).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        <= TOLERANCE
    )


def edge_metrics(condition, predicted):
    if not condition.any() or not predicted.any():
        return 0.0, 0.0, 0.0
    precision = float(edges_near(condition)[predicted].mean())
    recall = float(edges_near(predicted)[condition].mean())
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def score(output, detector):
    predictions = output / "edges"
    predictions.mkdir(exist_ok=True)
    rows = []
    for position, line in enumerate(
        (output / "requests.jsonl").read_text().splitlines()
    ):
        request = json.loads(line)
        with Image.open(request["image"]) as image:
            condition = np.asarray(image.convert("L")) >= 128
        with Image.open(request["output"]) as image:
            predicted = (
                np.asarray(detect(detector, image.convert("RGB")).convert("L")) >= 128
            )
        precision, recall, f1 = edge_metrics(condition, predicted)
        Image.fromarray(predicted.astype(np.uint8) * 255).save(
            predictions / f"{position:03d}.png"
        )
        rows.append(
            {"position": position, "precision": precision, "recall": recall, "f1": f1}
        )
    result = {
        "samples": rows,
        "mean_f1": mean(row["f1"] for row in rows),
        "tolerance": TOLERANCE,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "score"))
    args = parser.parse_args()
    run = prepare if args.phase == "prepare" else score
    run(Path("/outputs"), load_detector())


if __name__ == "__main__":
    main()
