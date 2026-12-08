"""Compare VFusion3D meshes with the five registered GSO reference scans."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np

from evaluation.gso_tableware.score import chamfer
from evaluation.gso_vfusion.data import prepare

ROOT = Path(__file__).resolve().parents[2]


def main(model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = ROOT / "tianyi" / "models" / args.model / "config.json"
    fixtures = list(prepare(args.output_dir))
    inference = import_module(f"{model_package}.{args.model}.infer")
    model = inference.load_model(config)
    scores = []
    for fixture, image, reference in fixtures:
        mesh = image.with_name("mesh.obj")
        inference.export_mesh(model, image, mesh, fixture["seed"])
        result = chamfer(mesh, reference, np.asarray(fixture["gt_transform"]))
        scores.append(
            {"object_key": fixture["object_key"], "seed": fixture["seed"], **result}
        )
    metrics = {
        "metric": "GSO5 bbox-normalized rigid-ICP symmetric Euclidean Chamfer-L1",
        "value": float(np.mean([row["chamfer"] for row in scores])),
        "objects": scores,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
