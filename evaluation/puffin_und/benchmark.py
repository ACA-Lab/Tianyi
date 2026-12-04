"""Prepare the three Puffin-Und images and score camera parameter errors."""

import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean

from huggingface_hub import hf_hub_download

FIXTURES = Path(__file__).with_name("fixtures.json")
BENCHMARK = "benchmark/Puffin-Und"
CAMERA = re.compile(r"([+-]?\d+\.\d+)\s*,\s*([+-]?\d+\.\d+)\s*,\s*([+-]?\d+\.\d+)")


def prepare(output):
    config = json.loads(FIXTURES.read_text())
    source = {
        "repo_id": config["repo_id"],
        "revision": config["revision"],
        "repo_type": "dataset",
    }
    files = {"cameras.csv": config["camera_csv_sha256"], **config["images"]}
    for name, digest in files.items():
        data = Path(
            hf_hub_download(**source, filename=f"{BENCHMARK}/{name}")
        ).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Puffin-Und file differs from the frozen fixture: {name}")
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    requests = [str(output / name) for name in config["images"]]
    (output / "requests.json").write_text(json.dumps(requests) + "\n")


def score(output):
    config = json.loads(FIXTURES.read_text())
    with (output / "cameras.csv").open() as file:
        truth = {row["fname"]: row for row in csv.DictReader(file)}
    predictions = json.loads((output / "predictions.json").read_text())
    if [row["id"] for row in predictions] != [
        Path(name).name for name in config["images"]
    ]:
        raise ValueError("Predictions must cover the three frozen images in order")
    fields = ("roll", "pitch", "vfov")
    per_image = {}
    for row in predictions:
        match = CAMERA.search(row["output_text"])
        if match is None:
            raise ValueError(f"Missing camera parameters for {row['id']}")
        target = truth[row["id"]]
        estimate = list(map(float, match.groups()))
        width, height = int(target["width"]), int(target["height"])
        if height > width:
            estimate[2] = 2 * math.atan(math.tan(estimate[2] / 2) * height / width)
        per_image[row["id"]] = {
            field: abs(value - float(target[field])) * 180 / math.pi
            for field, value in zip(fields, estimate, strict=True)
        }

    metrics = {
        "sample_count": len(per_image),
        "mean_absolute_error_degrees": {
            field: mean(errors[field] for errors in per_image.values())
            for field in fields
        },
        "per_image": per_image,
    }
    report = json.dumps(metrics, indent=2)
    (output / "metrics.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    {"prepare": prepare, "score": score}[sys.argv[1]](Path("/outputs"))
