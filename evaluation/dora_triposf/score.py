"""Measure symmetric Chamfer-L1 for the five reconstructed Dora meshes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from remotezip import RemoteZip
from scipy.spatial import cKDTree

from evaluation.gso_tableware.score import sampled_surface
from tianyi.models.triposf.infer import load_model, reconstruct

DATASET = (
    "https://huggingface.co/datasets/aruichen/Dora-bench-256/resolve/"
    "72153f7578d8a0c33d8bf97e65c233e99feab57f/dora-bench-256.zip"
)


def prepare(output):
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    with RemoteZip(DATASET, timeout=60) as archive:
        for fixture in fixtures:
            folder = output / f"{fixture['position']:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            mesh = folder / "input.obj"
            data = archive.read(fixture["zip_member"])
            if hashlib.sha256(data).hexdigest() != fixture["sha256"]:
                raise ValueError(f"Mesh content differs for {fixture['zip_member']}")
            mesh.write_bytes(data)
            yield fixture, mesh


def chamfer(reconstruction, reference):
    predicted, target = sampled_surface(reconstruction), sampled_surface(reference)
    forward = float(cKDTree(target).query(predicted)[0].mean())
    backward = float(cKDTree(predicted).query(target)[0].mean())
    return {
        "chamfer_l1": (forward + backward) / 2,
        "reconstruction_to_gt": forward,
        "gt_to_reconstruction": backward,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["triposf"])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    fixtures = list(prepare(args.output_dir))
    model = load_model()
    results = []
    for fixture, mesh in fixtures:
        seed = 42 + fixture["position"]
        normalized = mesh.with_name("input_normalized.obj")
        output = mesh.with_name("reconstruction.obj")
        reconstruct(model, mesh, output, normalized, seed)
        results.append(
            {
                "position": fixture["position"],
                "seed": seed,
                **chamfer(output, normalized),
            }
        )
    metrics = {
        "metric": "Dora Level 1 symmetric Chamfer-L1",
        "value": float(np.mean([row["chamfer_l1"] for row in results])),
        "objects": results,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
