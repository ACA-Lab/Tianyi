"""Compare VFusion3D meshes with the five registered GSO reference scans."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.gso_tableware.score import chamfer
from evaluation.gso_vfusion.data import prepare
from tianyi.models.vfusion3d.infer import export_mesh, load_model

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = ROOT / "tianyi" / "models" / args.model / "config.json"
    fixtures = list(prepare(args.output_dir))
    model = load_model(config)
    scores = []
    for fixture, image, reference in fixtures:
        mesh = image.with_name("mesh.obj")
        export_mesh(model, image, mesh, fixture["seed"])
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
