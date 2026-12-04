"""Generate and score the five registered GSO meshes for WaLa-SV-1B."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.gso_tableware.score import chamfer
from evaluation.gso_vfusion.data import prepare
from tianyi.models.wala_sv_1b.infer import export_mesh, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/gso_wala"))
    output = parser.parse_args().output_dir
    fixtures = list(prepare(output))
    model = load_model()
    scores = []
    for fixture, image, reference in fixtures:
        mesh = image.with_name("mesh.obj")
        export_mesh(model, image, mesh, seed=42, scale=1.8, steps=5)
        result = chamfer(mesh, reference, np.asarray(fixture["gt_transform"]))
        scores.append({"object_key": fixture["object_key"], "seed": 42, **result})
    metrics = {
        "metric": "GSO5 bbox-normalized rigid-ICP symmetric Euclidean Chamfer-L1",
        "value": float(np.mean([row["chamfer"] for row in scores])),
        "objects": scores,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
