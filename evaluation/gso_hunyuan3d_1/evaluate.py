"""Evaluate Hunyuan3D-1 Standard on ten registered GSO objects."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.gso_registered_data import prepare_registered_rgb
from evaluation.gso_tableware.score import chamfer
from tianyi.models.hunyuan3d_1.infer import load_model, reconstruct


def main(*, device="cuda:0", generate=reconstruct):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/gso_hunyuan3d_1")
    )
    output = parser.parse_args().output_dir
    fixtures = list(prepare_registered_rgb(output, count=10))
    model = load_model(device)
    scores = []
    for position, row, directory in fixtures:
        seed = 42 + position
        mesh = generate(model, directory / "input.png", directory, seed=seed, steps=50)
        result = chamfer(
            mesh, directory / "reference.obj", np.asarray(row["gt_transform"])
        )
        scores.append({"object_key": row["object_key"], "seed": seed, **result})
    metrics = {
        "metric": "GSO10 registered surface Chamfer-L1",
        "value": float(np.mean([row["chamfer"] for row in scores])),
        "score_count": len(scores),
        "objects": scores,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
