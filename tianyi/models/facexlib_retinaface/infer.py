"""Detect faces with FaceXLib RetinaFace ResNet50."""

import argparse
import json
from pathlib import Path

import cv2
import torch
from facexlib.detection import init_detection_model
from huggingface_hub import hf_hub_download


def detect(detector, path, config):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image {path}")
    with torch.inference_mode():
        detections = detector.detect_faces(image, **config["detection"])
    return [
        {"box_xyxy": row[:4].tolist(), "score": float(row[4])} for row in detections
    ]


def main(*, device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = Path(hf_hub_download(**config["checkpoint"]))
    detector = init_detection_model(
        "retinaface_resnet50", device=device, model_rootpath=str(checkpoint.parent)
    )
    if args.manifest:
        root = args.manifest.parent
        samples = json.loads(args.manifest.read_text())["samples"]
    else:
        root = args.image.parent
        samples = [{"image_id": args.image.name, "file": args.image.name}]
    predictions = [
        {
            "image_id": sample["image_id"],
            "detections": detect(detector, root / sample["file"], config),
        }
        for sample in samples
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(predictions) + "\n")


if __name__ == "__main__":
    main()
