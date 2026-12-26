"""Prepare the registered GSO views and score their reconstructed meshes."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.gso_registered_data import FIXTURES, prepare_registered_rgb
from evaluation.gso_similarity import score_mesh

OUTPUT = Path("/outputs")
COUNT = 10


def prepare():
    cases = [
        {
            "image": str(directory / "input.png"),
            "mesh": str(directory / "mesh.ply"),
            "seed": 42 + position,
        }
        for position, _, directory in prepare_registered_rgb(OUTPUT, count=COUNT)
    ]
    (OUTPUT / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")


def score(output=OUTPUT):
    fixtures = json.loads(FIXTURES.read_text())
    registered = [(i, row) for i, row in enumerate(fixtures) if "gt_transform" in row]
    scores = []
    for i, row in registered[:COUNT]:
        key = row["object_key"]
        directory = output / key.rsplit("/", 1)[-1]
        result = score_mesh(
            directory / "mesh.ply",
            directory / "reference.obj",
            np.asarray(row["gt_transform"]),
        )
        scores.append({"object_key": key, "seed": 42 + i, **result})
    metrics = {
        "metric": "GSO10 similarity-ICP symmetric squared Chamfer",
        "value": float(np.mean([row["squared_chamfer"] for row in scores])),
        "score_count": len(scores),
        "objects": scores,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics["value"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "score"])
    {"prepare": prepare, "score": score}[parser.parse_args().stage]()
