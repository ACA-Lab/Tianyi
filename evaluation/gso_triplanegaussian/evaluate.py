"""Evaluate TriplaneGaussian on ten registered Google Scanned Objects."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.gso_registered_data import prepare_registered_rgb
from evaluation.gso_similarity import score_mesh
from tianyi.models.triplanegaussian.infer import reconstruct


def main(*, run=reconstruct):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/gso_triplanegaussian")
    )
    output = parser.parse_args().output_dir
    fixtures = list(prepare_registered_rgb(output, count=10))
    run(
        [
            (directory / "input.png", directory / "mesh.ply", 42 + position)
            for position, _, directory in fixtures
        ]
    )
    scores = []
    for position, row, directory in fixtures:
        score = score_mesh(
            directory / "mesh.ply",
            directory / "reference.obj",
            np.asarray(row["gt_transform"]),
        )
        scores.append({"object_key": row["object_key"], "seed": 42 + position, **score})
    metrics = {
        "metric": "GSO10 similarity-ICP symmetric squared Chamfer",
        "value": float(np.mean([row["squared_chamfer"] for row in scores])),
        "score_count": len(scores),
        "objects": scores,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
