"""Run RetinaFace and score the frozen 100-image WIDER FACE validation protocol."""

import argparse
import hashlib
import json
import os
import subprocess
from collections import defaultdict
from itertools import islice, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

from evaluation.wider_face.score import score

ROOT = Path(__file__).resolve().parents[2]
DATASET = (
    "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/"
    "db171f1b7fedf4d3453e81297ff02f9915356d19/data"
)


def face_boxes(annotations):
    lines = iter(annotations.splitlines())
    for image_id in lines:
        if not image_id.strip():
            continue
        boxes = []
        for _ in range(int(next(lines))):
            x, y, width, height, _, _, _, invalid, _, _ = map(int, next(lines).split())
            if invalid == 0 and width > 0 and height > 0:
                boxes.append([x, y, x + width, y + height])
        yield image_id, boxes


def select_samples(annotations):
    events = defaultdict(list)
    for image_id, boxes in sorted(face_boxes(annotations)):
        if boxes:
            events[image_id.split("/", 1)[0]].append(
                {
                    "image_id": image_id,
                    "boxes_xyxy": boxes,
                    "file": f"images/{image_id}",
                }
            )
    rows = (
        sample
        for round_samples in zip_longest(*(events[event] for event in sorted(events)))
        for sample in round_samples
        if sample is not None
    )
    return list(islice(rows, 100))


def fetch_archive(directory, filename, expected):
    archive = directory / filename
    urlretrieve(f"{DATASET}/{filename}", archive)
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"WIDER FACE archive checksum mismatch for {filename}")
    return archive


def prepare(output):
    with TemporaryDirectory(dir=output) as directory:
        downloads = Path(directory)
        annotation_zip = fetch_archive(
            downloads,
            "wider_face_split.zip",
            "c7561e4f5e7a118c249e0a5c5c902b0de90bbf120d7da9fa28d99041f68a8a5c",
        )
        image_zip = fetch_archive(
            downloads,
            "WIDER_val.zip",
            "f9efbd09f28c5d2d884be8c0eaef3967158c866a593fc36ab0413e4b2a58a17a",
        )
        with ZipFile(annotation_zip) as archive:
            annotations = archive.read("wider_face_split/wider_face_val_bbx_gt.txt")
        samples = select_samples(annotations.decode())
        with ZipFile(image_zip) as archive:
            for sample in samples:
                target = output / sample["file"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(
                    archive.read(f"WIDER_val/images/{sample['image_id']}")
                )
    (output / "annotations.json").write_text(json.dumps({"samples": samples}) + "\n")
    return samples


def evaluate(output, launcher):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    samples = prepare(output)
    subprocess.run(
        [
            launcher,
            "--manifest",
            "/outputs/annotations.json",
            "--output",
            "/outputs/predictions.json",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output)},
        check=True,
    )
    predictions = json.loads((output / "predictions.json").read_text())
    metrics = json.dumps(score(samples, predictions), indent=2)
    (output / "metrics.json").write_text(metrics + "\n")
    print(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/wider_face"))
    args = parser.parse_args()
    evaluate(args.output_dir, ROOT / "tianyi/models/facexlib_retinaface/run.sh")


if __name__ == "__main__":
    main()
