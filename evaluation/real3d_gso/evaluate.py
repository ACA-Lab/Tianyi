"""Evaluate Real3D on the first three registered GSO fixtures."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.gso_registered_data import prepare_registered_rgb
from evaluation.gso_tableware.score import chamfer
from tianyi.models.real3d.infer import CONFIG, load_model, reconstruct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/real3d/gso3"))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    fixtures = list(prepare_registered_rgb(args.output_dir, count=3))
    config = json.loads(CONFIG.read_text())
    if not args.score_only:
        model = load_model(config)
        for position, _, directory in fixtures:
            reconstruct(
                model,
                directory / "input.png",
                directory / "mesh.obj",
                config,
                42 + position,
            )

    results = []
    for position, row, directory in fixtures:
        result = chamfer(
            directory / "mesh.obj",
            directory / "reference.obj",
            np.asarray(row["gt_transform"]),
        )
        results.append(
            {"object_key": row["object_key"], "seed": 42 + position, **result}
        )
    metrics = {
        "metric": "GSO3 bbox-normalized ICP-aligned symmetric surface Chamfer-L1",
        "value": float(np.mean([row["chamfer"] for row in results])),
        "per_sample": results,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
