"""Prepare public GSO inputs and score the Stable Fast 3D meshes."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from evaluation.gso_sf3d.data import prepare
from evaluation.gso_tableware.score import chamfer

OUTPUT = Path("/outputs")
FIXTURES = Path(__file__).with_name("fixtures.json")


def prepare_inputs(output=OUTPUT):
    requests = [
        {"image": str(image), "mesh": str(image.with_name("mesh.glb"))}
        for _, image, _ in prepare(output)
    ]
    (output / "cases.json").write_text(json.dumps(requests, indent=2) + "\n")


def score(output=OUTPUT):
    rows = []
    for fixture in json.loads(FIXTURES.read_text()):
        key = fixture["object_key"]
        directory = output / key.rsplit("/", 1)[-1]
        result = chamfer(directory / "mesh.glb", directory / "reference.obj", np.eye(4))
        rows.append({"object_key": key, **result})
    value = math.fsum(row["chamfer"] for row in rows) / len(rows)
    metrics = {
        "metric": "GSO10 mean bidirectional Chamfer",
        "value": value,
        "objects": rows,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "score"])
    {"prepare": prepare_inputs, "score": score}[parser.parse_args().stage]()
