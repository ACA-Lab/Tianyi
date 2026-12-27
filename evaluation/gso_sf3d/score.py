"""Generate and score the ten meshes from the Stable Fast 3D GSO evaluation."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from evaluation.gso_sf3d.data import prepare
from evaluation.gso_tableware.score import chamfer
from tianyi.models.stable_fast_3d.infer import export_mesh, load_model


def main(model_loader=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["stable_fast_3d"])
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    fixtures = list(prepare(args.output_dir))
    model = model_loader()
    scores = []
    for key, image, reference in fixtures:
        predicted = image.with_name("mesh.glb")
        export_mesh(model, image, predicted)
        # The reported score used scans in their original object coordinates.
        result = chamfer(predicted, reference, np.eye(4))
        scores.append({"object_key": key, **result})
    metrics = {
        "metric": "CD (GSO10 partial, 10/50)",
        "value": math.fsum(row["chamfer"] for row in scores) / len(scores),
        "objects": scores,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
