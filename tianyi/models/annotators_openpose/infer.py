"""Detect BODY_18 keypoints with the ControlNet OpenPose annotator."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from annotator.openpose.body import Body
from annotator.openpose.util import draw_bodypose
from huggingface_hub import hf_hub_download

REPO = "lllyasviel/Annotators"
REVISION = "982e7edaec38759d914a963c48c4726685de7d96"


def load_detector():
    return Body(hf_hub_download(REPO, "body_pose_model.pth", revision=REVISION))


def detect(detector, path, pose_path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    candidates, people = detector(image)
    pose = draw_bodypose(np.zeros_like(image), candidates, people)
    if not cv2.imwrite(str(pose_path), pose):
        raise OSError(f"Cannot write pose map: {pose_path}")
    return {"candidate": candidates.tolist(), "subset": people.tolist()}


def main(*, load=load_detector):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--requests", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    detector = load()
    if args.image:
        record = detect(detector, args.image, output / "pose.png")
        (output / "keypoints.json").write_text(json.dumps(record, indent=2) + "\n")
        return

    maps = output / "pose_maps"
    maps.mkdir(exist_ok=True)
    records = []
    for row in json.loads(args.requests.read_text()):
        image_id = row["image_id"]
        result = detect(detector, row["path"], maps / f"{image_id:012d}.png")
        records.append({"image_id": image_id, **result})
    (output / "raw_keypoints.json").write_text(
        json.dumps(records, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
